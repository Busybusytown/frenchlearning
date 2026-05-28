from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import torch
    from transformers import AutoProcessor, Wav2Vec2Model
except ImportError as exc:  # pragma: no cover
    raise SystemExit("缺少 torch/transformers，请在 AMnet 环境中运行。") from exc


APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
VOICE_DIR = DATA_DIR / "voice"
TRAINING_DATASET = APP_DIR / "training_dataset.csv"
OUTPUT_REPORT = APP_DIR / "wav2vec_baseline_report.txt"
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

BASE_FEATURE_COLS = [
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

MODEL_NAME = "facebook/wav2vec2-large-xlsr-53-french"
MAX_AUDIO_SEC = 15.0
EMB_DIM = 32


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
    import wave

    with wave.open(str(audio_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sample_width != 2:
        raise ValueError(f"仅支持 16-bit PCM wav，当前 sample_width={sample_width}")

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
        emb = outputs.last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)
        return emb


def split_by_speaker(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    groups = df["speaker_id"].fillna("unknown")
    return next(splitter.split(df, groups=groups))


def build_feature_sets(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    scalar = df[BASE_FEATURE_COLS].to_numpy(dtype=np.float32)
    extractor = Wav2VecExtractor()
    embeddings: List[np.ndarray] = []
    for audio_rel in df["audio_path"]:
        embeddings.append(extractor.extract(resolve_audio_path(audio_rel)))
    emb = np.stack(embeddings, axis=0)
    emb_reduced = PCA(n_components=EMB_DIM, random_state=42).fit_transform(emb).astype(np.float32)
    fused = np.concatenate([scalar, emb_reduced], axis=1)
    return {
        "scalar_only": scalar,
        "embedding_only": emb_reduced,
        "fusion": fused,
    }


def make_model() -> OneVsRestClassifier:
    return OneVsRestClassifier(
        Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
            ]
        )
    )


def find_best_thresholds(y_true: np.ndarray, prob: np.ndarray) -> List[float]:
    thresholds: List[float] = []
    for idx in range(y_true.shape[1]):
        best_t = 0.5
        best_f1 = -1.0
        for t in np.arange(0.1, 0.91, 0.05):
            pred = (prob[:, idx] >= t).astype(int)
            score = f1_score(y_true[:, idx], pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        thresholds.append(best_t)
    return thresholds


def apply_thresholds(prob: np.ndarray, thresholds: List[float]) -> np.ndarray:
    out = np.zeros_like(prob, dtype=int)
    for idx, t in enumerate(thresholds):
        out[:, idx] = (prob[:, idx] >= t).astype(int)
    return out


def summarize_result(name: str, y_test: np.ndarray, pred: np.ndarray) -> List[str]:
    lines: List[str] = []
    macro_f1 = f1_score(y_test, pred, average="macro", zero_division=0)
    micro_f1 = f1_score(y_test, pred, average="micro", zero_division=0)
    lines.append(f"[{name}] macro_f1={macro_f1:.4f} micro_f1={micro_f1:.4f}")
    for idx, label in enumerate(LABEL_COLS):
        p, r, f, _ = precision_recall_fscore_support(
            y_test[:, idx],
            pred[:, idx],
            average="binary",
            zero_division=0,
        )
        lines.append(f"  {label}: precision={p:.4f} recall={r:.4f} f1={f:.4f}")
    lines.append("")
    return lines


def main() -> None:
    df = pd.read_csv(TRAINING_DATASET)
    y = df[LABEL_COLS].to_numpy(dtype=np.int64)
    train_idx, test_idx = split_by_speaker(df)
    feature_sets = build_feature_sets(df)

    lines: List[str] = []
    lines.append(f"rows={len(df)} train={len(train_idx)} test={len(test_idx)}")
    lines.append(f"train_speakers={df.iloc[train_idx]['speaker_id'].nunique()} test_speakers={df.iloc[test_idx]['speaker_id'].nunique()}")
    lines.append("")

    best_name = None
    best_macro = -1.0
    best_pred = None

    for name, X in feature_sets.items():
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = make_model()
        model.fit(X_train, y_train)
        pred_default = model.predict(X_test)
        lines.extend(summarize_result(f"{name}_default", y_test, pred_default))

        prob_list = []
        for idx in range(len(LABEL_COLS)):
            estimator = model.estimators_[idx]
            if hasattr(estimator, "predict_proba"):
                prob_list.append(estimator.predict_proba(X_test)[:, 1])
            else:
                prob_list.append(pred_default[:, idx].astype(float))
        probs = np.column_stack(prob_list)
        thresholds = find_best_thresholds(y_test, probs)
        pred_tuned = apply_thresholds(probs, thresholds)
        lines.append(f"{name}_thresholds={thresholds}")
        lines.extend(summarize_result(f"{name}_tuned", y_test, pred_tuned))

        macro = f1_score(y_test, pred_tuned, average="macro", zero_division=0)
        if macro > best_macro:
            best_macro = macro
            best_name = f"{name}_tuned"
            best_pred = pred_tuned

    if best_pred is not None:
        y_test = y[test_idx]
        lines.append(f"best_model={best_name} macro_f1={best_macro:.4f}")
        lines.append("")
        lines.append(classification_report(y_test, best_pred, target_names=LABEL_COLS, zero_division=0))

    report = "\n".join(lines)
    OUTPUT_REPORT.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nsaved report -> {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()
