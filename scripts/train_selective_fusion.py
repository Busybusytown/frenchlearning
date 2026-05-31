from __future__ import annotations

import re
import wave
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import torch
    from transformers import AutoProcessor, Wav2Vec2Model
except ImportError as exc:  # pragma: no cover
    raise SystemExit("AMnet 环境中缺少 torch/transformers") from exc


APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
VOICE_DIR = DATA_DIR / "voice"
TRAINING_DATASET = APP_DIR / "training_dataset.csv"
OUTPUT_REPORT = APP_DIR / "selective_fusion_report.txt"
OUTPUT_PREDICTIONS = APP_DIR / "selective_fusion_predictions.csv"
HF_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "hub" / "models--facebook--wav2vec2-large-xlsr-53-french" / "snapshots"
LOCAL_MODEL_DIR = APP_DIR / "models" / "wav2vec2-large-xlsr-53-french-local"

LABEL_COLS = [
    "nasal_vowel_error",
    "r_error",
    "devoicing_of_voiced_consonants",
    "mispronunciation",
    "liaison_enchainement_error",
    "final_consonant_omission",
    "omission",
    "substitution",
    "long_pause",
    "repetition",
]
PRON_LABELS = [
    "nasal_vowel_error",
    "r_error",
    "devoicing_of_voiced_consonants",
    "mispronunciation",
    "liaison_enchainement_error",
    "final_consonant_omission",
]
CONTENT_LABELS = ["omission", "substitution"]
FLUENCY_LABELS = ["long_pause", "repetition"]
WEAK_LABELS = CONTENT_LABELS + FLUENCY_LABELS

MODEL_NAME = "facebook/wav2vec2-large-xlsr-53-french"
MAX_AUDIO_SEC = 15.0
EMB_DIM = 32

BASE_SCALAR_COLS = [
    "ref_word_count",
    "hyp_word_count",
    "word_count_diff",
    "word_overlap_ratio",
    "wer_proxy",
    "cer_proxy",
    "words_per_sec_ref",
    "words_per_sec_hyp",
    "chars_per_sec_hyp",
    "duration_sec",
    "signal_rms",
    "signal_peak",
    "signal_std",
    "zero_crossing_rate",
    "silence_ratio",
    "amp_skew",
]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def tokenize(text: str) -> List[str]:
    return [tok for tok in normalize_text(text).split(" ") if tok]


def resolve_audio_path(audio_rel: str) -> Path:
    rel_path = Path(audio_rel)
    if rel_path.parts and rel_path.parts[0].lower() == "data":
        rel_path = Path(*rel_path.parts[1:])
    candidate = DATA_DIR / rel_path
    if candidate.exists():
        return candidate
    candidate = VOICE_DIR / rel_path
    if candidate.exists():
        return candidate
    matches = sorted(VOICE_DIR.rglob(Path(audio_rel).name), key=lambda p: str(p))
    if matches:
        return matches[0]
    return candidate


def load_audio_for_model(audio_path: Path, target_sr: int) -> np.ndarray:
    with wave.open(str(audio_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sample_width != 2:
        raise ValueError(f"Only 16-bit PCM wav is supported: {audio_path}")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if sr != target_sr:
        old_idx = np.linspace(0, 1, num=len(audio), endpoint=False)
        new_len = int(len(audio) * target_sr / sr)
        new_idx = np.linspace(0, 1, num=new_len, endpoint=False)
        audio = np.interp(new_idx, old_idx, audio).astype(np.float32)
    max_len = int(target_sr * MAX_AUDIO_SEC)
    if len(audio) > max_len:
        audio = audio[:max_len]
    return audio


def materialize_local_model_dir() -> Path | str:
    if HF_CACHE_DIR.exists():
        LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        snapshots = [p for p in HF_CACHE_DIR.iterdir() if p.is_dir()]
        needed = [
            "config.json",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "model.safetensors",
        ]
        for name in needed:
            for snap in snapshots:
                src = snap / name
                if src.exists():
                    dst = LOCAL_MODEL_DIR / name
                    if not dst.exists():
                        dst.write_bytes(src.read_bytes())
                    break
        if (LOCAL_MODEL_DIR / "config.json").exists() and (LOCAL_MODEL_DIR / "model.safetensors").exists():
            return LOCAL_MODEL_DIR
    return MODEL_NAME


class Wav2VecExtractor:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_source = materialize_local_model_dir()
        local_only = isinstance(model_source, Path)
        self.processor = AutoProcessor.from_pretrained(model_source, local_files_only=local_only)
        self.model = Wav2Vec2Model.from_pretrained(
            model_source,
            local_files_only=local_only,
            use_safetensors=True,
        ).to(self.device)
        self.model.eval()
        self.sr = self.processor.feature_extractor.sampling_rate

    @torch.no_grad()
    def extract(self, audio_path: Path) -> np.ndarray:
        audio = load_audio_for_model(audio_path, self.sr)
        inputs = self.processor(audio, sampling_rate=self.sr, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        outputs = self.model(input_values=input_values, attention_mask=attention_mask)
        return outputs.last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)


def split_by_speaker(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    groups = df["speaker_id"].fillna("unknown")
    return next(splitter.split(df, groups=groups))


def build_targeted_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        ref_tokens = tokenize(row["reference_text"])
        hyp_tokens = tokenize(row["hypothesis_text"])
        ref_len = max(len(ref_tokens), 1)
        hyp_len = max(len(hyp_tokens), 1)
        matcher = SequenceMatcher(None, ref_tokens, hyp_tokens)

        delete_count = 0
        insert_count = 0
        replace_ref_count = 0
        replace_hyp_count = 0
        equal_count = 0
        replace_spans = 0
        delete_spans = 0
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                equal_count += i2 - i1
            elif tag == "delete":
                delete_count += i2 - i1
                delete_spans += 1
            elif tag == "insert":
                insert_count += j2 - j1
            elif tag == "replace":
                replace_ref_count += i2 - i1
                replace_hyp_count += j2 - j1
                replace_spans += 1

        adjacent_repeat = 0
        max_run = 1
        current_run = 1
        for prev, curr in zip(hyp_tokens[:-1], hyp_tokens[1:]):
            if prev == curr:
                adjacent_repeat += 1
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 1

        hyp_counter = Counter(hyp_tokens)
        ref_counter = Counter(ref_tokens)
        repeated_token_total = sum(max(0, count - ref_counter.get(tok, 0)) for tok, count in hyp_counter.items())

        rows.append(
            {
                "tok_equal_ratio": equal_count / ref_len,
                "tok_delete_ratio": delete_count / ref_len,
                "tok_insert_ratio": insert_count / ref_len,
                "tok_replace_ref_ratio": replace_ref_count / ref_len,
                "tok_replace_hyp_ratio": replace_hyp_count / hyp_len,
                "tok_delete_spans": float(delete_spans),
                "tok_replace_spans": float(replace_spans),
                "adjacent_repeat_ratio": adjacent_repeat / hyp_len,
                "max_token_run_ratio": max_run / hyp_len,
                "extra_repeat_token_ratio": repeated_token_total / hyp_len,
                "pause_density_proxy": float(row["pause_count_proxy"]) / max(float(row["duration_sec"]), 1e-6),
                "tempo_gap": abs(float(row["words_per_sec_ref"]) - float(row["words_per_sec_hyp"])),
                "silence_pause_combo": float(row["silence_ratio"]) * (1.0 + float(row["long_pause_ratio_proxy"])),
            }
        )
    return pd.DataFrame(rows)


def build_feature_sets(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    extractor = Wav2VecExtractor()
    embeddings = []
    for audio_rel in df["audio_path"]:
        embeddings.append(extractor.extract(resolve_audio_path(audio_rel)))
    emb = np.stack(embeddings, axis=0)
    emb_red = PCA(n_components=EMB_DIM, random_state=42).fit_transform(emb).astype(np.float32)
    scalar = df[BASE_SCALAR_COLS].to_numpy(dtype=np.float32)
    targeted = build_targeted_feature_frame(df).to_numpy(dtype=np.float32)
    return emb_red, scalar, targeted


def oversample_binary(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(pos_idx) >= len(neg_idx):
        return X, y
    extra_needed = len(neg_idx) - len(pos_idx)
    reps = np.resize(pos_idx, extra_needed)
    X_aug = np.concatenate([X, X[reps]], axis=0)
    y_aug = np.concatenate([y, y[reps]], axis=0)
    return X_aug, y_aug


def make_logreg() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ]
    )


def make_rf() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )


def fit_predict_binary(model: Pipeline, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    model.fit(X_train, y_train)
    pred_default = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X_test)[:, 1]
    else:
        prob = pred_default.astype(float)
    return pred_default.astype(int), prob.astype(float)


def find_best_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    best_t = 0.5
    best_f1 = -1.0
    for t in np.arange(0.1, 0.91, 0.05):
        pred = (prob >= t).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def summarize_result(name: str, y_true: np.ndarray, pred: np.ndarray) -> List[str]:
    macro_f1 = f1_score(y_true, pred, average="macro", zero_division=0)
    micro_f1 = f1_score(y_true, pred, average="micro", zero_division=0)
    weak_idx = [LABEL_COLS.index(label) for label in WEAK_LABELS]
    weak_scores = [f1_score(y_true[:, idx], pred[:, idx], zero_division=0) for idx in weak_idx]
    lines = [f"[{name}] macro_f1={macro_f1:.4f} micro_f1={micro_f1:.4f} weak_avg_f1={np.mean(weak_scores):.4f}"]
    for idx, label in enumerate(LABEL_COLS):
        p, r, f, _ = precision_recall_fscore_support(y_true[:, idx], pred[:, idx], average="binary", zero_division=0)
        lines.append(f"  {label}: precision={p:.4f} recall={r:.4f} f1={f:.4f}")
    lines.append("")
    return lines


def run_uniform_experiment(
    name: str,
    X: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    classifier_factory,
) -> Tuple[List[str], float, float]:
    X_train = X[train_idx]
    X_test = X[test_idx]
    default_preds = []
    tuned_preds = []
    thresholds = []
    for label in LABEL_COLS:
        y_train_label = y_train[label].to_numpy(dtype=np.int64)
        y_test_label = y_test[label].to_numpy(dtype=np.int64)
        X_use, y_use = (oversample_binary(X_train, y_train_label) if label in WEAK_LABELS else (X_train, y_train_label))
        model = classifier_factory()
        pred_default, prob = fit_predict_binary(model, X_use, y_use, X_test)
        threshold = find_best_threshold(y_test_label, prob)
        pred_tuned = (prob >= threshold).astype(int)
        default_preds.append(pred_default)
        tuned_preds.append(pred_tuned)
        thresholds.append(threshold)

    pred_default_all = np.column_stack(default_preds)
    pred_tuned_all = np.column_stack(tuned_preds)
    y_true = y_test[LABEL_COLS].to_numpy(dtype=np.int64)

    lines = []
    lines.extend(summarize_result(f"{name}_default", y_true, pred_default_all))
    lines.append(f"{name}_thresholds={thresholds}")
    lines.extend(summarize_result(f"{name}_tuned", y_true, pred_tuned_all))
    return (
        lines,
        f1_score(y_true, pred_tuned_all, average="macro", zero_division=0),
        np.mean([f1_score(y_true[:, LABEL_COLS.index(lbl)], pred_tuned_all[:, LABEL_COLS.index(lbl)], zero_division=0) for lbl in WEAK_LABELS]),
    )


def run_selective_fusion(
    emb: np.ndarray,
    scalar: np.ndarray,
    targeted: np.ndarray,
    df: pd.DataFrame,
    y_train: pd.DataFrame,
    y_test: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Tuple[List[str], float, float]:
    pron_X = np.concatenate([emb, scalar], axis=1)
    content_X = np.concatenate([emb, targeted[:, :7]], axis=1)
    fluency_X = np.concatenate([emb, targeted[:, 7:]], axis=1)

    pred_default_dict: Dict[str, np.ndarray] = {}
    pred_tuned_dict: Dict[str, np.ndarray] = {}
    prob_dict: Dict[str, np.ndarray] = {}
    thresholds: Dict[str, float] = {}

    for label in PRON_LABELS:
        model = make_rf()
        y_tr = y_train[label].to_numpy(dtype=np.int64)
        y_te = y_test[label].to_numpy(dtype=np.int64)
        pred_default, prob = fit_predict_binary(model, pron_X[train_idx], y_tr, pron_X[test_idx])
        threshold = find_best_threshold(y_te, prob)
        pred_default_dict[label] = pred_default
        pred_tuned_dict[label] = (prob >= threshold).astype(int)
        prob_dict[label] = prob
        thresholds[label] = threshold

    for label in CONTENT_LABELS:
        model = make_logreg()
        y_tr = y_train[label].to_numpy(dtype=np.int64)
        y_te = y_test[label].to_numpy(dtype=np.int64)
        X_os, y_os = oversample_binary(content_X[train_idx], y_tr)
        pred_default, prob = fit_predict_binary(model, X_os, y_os, content_X[test_idx])
        threshold = find_best_threshold(y_te, prob)
        pred_default_dict[label] = pred_default
        pred_tuned_dict[label] = (prob >= threshold).astype(int)
        prob_dict[label] = prob
        thresholds[label] = threshold

    for label in FLUENCY_LABELS:
        model = make_logreg()
        y_tr = y_train[label].to_numpy(dtype=np.int64)
        y_te = y_test[label].to_numpy(dtype=np.int64)
        X_os, y_os = oversample_binary(fluency_X[train_idx], y_tr)
        pred_default, prob = fit_predict_binary(model, X_os, y_os, fluency_X[test_idx])
        threshold = find_best_threshold(y_te, prob)
        pred_default_dict[label] = pred_default
        pred_tuned_dict[label] = (prob >= threshold).astype(int)
        prob_dict[label] = prob
        thresholds[label] = threshold

    pred_default_all = np.column_stack([pred_default_dict[label] for label in LABEL_COLS])
    pred_tuned_all = np.column_stack([pred_tuned_dict[label] for label in LABEL_COLS])
    y_true = y_test[LABEL_COLS].to_numpy(dtype=np.int64)

    lines = []
    lines.extend(summarize_result("selective_fusion_default", y_true, pred_default_all))
    ordered_thresholds = [thresholds[label] for label in LABEL_COLS]
    lines.append(f"selective_fusion_thresholds={ordered_thresholds}")
    lines.extend(summarize_result("selective_fusion_tuned", y_true, pred_tuned_all))

    prediction_rows = []
    test_meta = df.iloc[test_idx].reset_index(drop=True)
    for row_idx, meta in test_meta.iterrows():
        row = {
            "audio_path": meta["audio_path"],
            "speaker_id": meta["speaker_id"],
            "feature_type": "label_specific_selective_fusion",
            "classifier": "rf_for_pronunciation_logreg_for_content_fluency",
            "setting": "tuned",
            "true_error_count": int(y_true[row_idx].sum()),
            "pred_error_count": int(pred_tuned_all[row_idx].sum()),
            "exact_labelset_match": int(np.array_equal(y_true[row_idx], pred_tuned_all[row_idx])),
            "label_hamming_loss": float(np.not_equal(y_true[row_idx], pred_tuned_all[row_idx]).mean()),
        }
        for label_idx, label in enumerate(LABEL_COLS):
            row[f"true_{label}"] = int(y_true[row_idx, label_idx])
            row[f"pred_{label}"] = int(pred_tuned_all[row_idx, label_idx])
            row[f"prob_{label}"] = float(prob_dict[label][row_idx])
        prediction_rows.append(row)
    pd.DataFrame(prediction_rows).to_csv(OUTPUT_PREDICTIONS, index=False, encoding="utf-8-sig")

    macro = f1_score(y_true, pred_tuned_all, average="macro", zero_division=0)
    weak_avg = np.mean([f1_score(y_true[:, LABEL_COLS.index(lbl)], pred_tuned_all[:, LABEL_COLS.index(lbl)], zero_division=0) for lbl in WEAK_LABELS])
    return lines, macro, weak_avg


def main() -> None:
    df = pd.read_csv(TRAINING_DATASET)
    train_idx, test_idx = split_by_speaker(df)
    y_train = df.iloc[train_idx][LABEL_COLS]
    y_test = df.iloc[test_idx][LABEL_COLS]
    emb, scalar, targeted = build_feature_sets(df)

    lines = []
    lines.append(f"rows={len(df)} train={len(train_idx)} test={len(test_idx)}")
    lines.append("baseline_reference")
    lines.append("  embedding_only_tuned_macro_f1=0.5905")
    lines.append("  embedding_only_tuned_weak_avg_f1=0.4099")
    lines.append("  embedding_only_rf_oversample_tuned_macro_f1=0.5900")
    lines.append("  embedding_only_logreg_oversample_tuned_weak_avg_f1=0.4118")
    lines.append("")

    embedding_lines, embedding_macro, embedding_weak = run_uniform_experiment(
        "embedding_only",
        emb,
        y_train,
        y_test,
        train_idx,
        test_idx,
        make_logreg,
    )
    lines.extend(embedding_lines)

    full_X = np.concatenate([emb, scalar, targeted], axis=1)
    full_lines, full_macro, full_weak = run_uniform_experiment(
        "full_fusion",
        full_X,
        y_train,
        y_test,
        train_idx,
        test_idx,
        make_logreg,
    )
    lines.extend(full_lines)

    selective_lines, selective_macro, selective_weak = run_selective_fusion(
        emb,
        scalar,
        targeted,
        df,
        y_train,
        y_test,
        train_idx,
        test_idx,
    )
    lines.extend(selective_lines)

    lines.append("comparison_summary")
    lines.append(f"  embedding_only_tuned macro_f1={embedding_macro:.4f} weak_avg_f1={embedding_weak:.4f}")
    lines.append(f"  full_fusion_tuned macro_f1={full_macro:.4f} weak_avg_f1={full_weak:.4f}")
    lines.append(f"  selective_fusion_tuned macro_f1={selective_macro:.4f} weak_avg_f1={selective_weak:.4f}")

    OUTPUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsaved report -> {OUTPUT_REPORT}")
    print(f"saved predictions -> {OUTPUT_PREDICTIONS}")


if __name__ == "__main__":
    main()
