from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error, mean_squared_error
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
REG_REPORT = APP_DIR / "score_regression_report.txt"
CLS_REPORT = APP_DIR / "score_classification_report.txt"
PRED_OUTPUT = APP_DIR / "score_predictions.csv"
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
SCORE_COLS = ["accuracy_score", "fluency_order_score", "smoothness_score"]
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
    "amp_p10",
    "amp_p90",
    "amp_iqr",
    "rms_frame_mean",
    "rms_frame_std",
    "rms_frame_p90",
    "spectral_centroid_mean",
    "spectral_centroid_std",
    "spectral_bandwidth_mean",
    "spectral_rolloff_mean",
    "dominant_freq_mean",
    "dominant_freq_std",
    "pause_count_proxy",
    "long_pause_ratio_proxy",
    "mfcc1_mean",
    "mfcc2_mean",
    "mfcc3_mean",
]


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


def build_feature_sets(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    extractor = Wav2VecExtractor()
    embeddings = []
    for audio_rel in df["audio_path"]:
        embeddings.append(extractor.extract(resolve_audio_path(audio_rel)))
    emb = np.stack(embeddings, axis=0)
    emb_red = PCA(n_components=EMB_DIM, random_state=42).fit_transform(emb).astype(np.float32)
    scalar = df[BASE_SCALAR_COLS].to_numpy(dtype=np.float32)
    errors = df[LABEL_COLS].to_numpy(dtype=np.float32)

    return {
        "accuracy_score": np.concatenate(
            [
                emb_red,
                scalar[:, [BASE_SCALAR_COLS.index("wer_proxy"), BASE_SCALAR_COLS.index("cer_proxy"), BASE_SCALAR_COLS.index("word_overlap_ratio")]],
                errors[:, [LABEL_COLS.index("nasal_vowel_error"), LABEL_COLS.index("mispronunciation"), LABEL_COLS.index("omission")]],
            ],
            axis=1,
        ),
        "fluency_order_score": np.concatenate(
            [
                emb_red,
                scalar[:, [BASE_SCALAR_COLS.index("word_count_diff"), BASE_SCALAR_COLS.index("words_per_sec_hyp"), BASE_SCALAR_COLS.index("pause_count_proxy") if "pause_count_proxy" in BASE_SCALAR_COLS else 0]],
                errors[:, [LABEL_COLS.index("liaison_enchainement_error"), LABEL_COLS.index("omission"), LABEL_COLS.index("substitution")]],
            ],
            axis=1,
        ),
        "smoothness_score": np.concatenate(
            [
                emb_red,
                scalar[:, [BASE_SCALAR_COLS.index("silence_ratio"), BASE_SCALAR_COLS.index("rms_frame_std"), BASE_SCALAR_COLS.index("long_pause_ratio_proxy") if "long_pause_ratio_proxy" in BASE_SCALAR_COLS else 0]],
                errors[:, [LABEL_COLS.index("long_pause"), LABEL_COLS.index("repetition"), LABEL_COLS.index("omission")]],
            ],
            axis=1,
        ),
    }


def qwk_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def clip_round_regression(pred: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(pred), 0, 5).astype(int)


def make_reg_models() -> Dict[str, Pipeline]:
    return {
        "ridge": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "rf_reg": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=1)),
            ]
        ),
        "et_reg": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", ExtraTreesRegressor(n_estimators=400, max_depth=10, random_state=42, n_jobs=1)),
            ]
        ),
    }


def make_cls_models() -> Dict[str, Pipeline]:
    return {
        "logreg_cls": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=3000, class_weight="balanced", multi_class="auto")),
            ]
        ),
        "rf_cls": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=1)),
            ]
        ),
    }


def main() -> None:
    df = pd.read_csv(TRAINING_DATASET)
    train_idx, test_idx = split_by_speaker(df)
    feature_sets = build_feature_sets(df)

    reg_lines: List[str] = []
    cls_lines: List[str] = []
    pred_rows: List[Dict[str, object]] = []

    reg_lines.append(f"rows={len(df)} train={len(train_idx)} test={len(test_idx)}")
    cls_lines.append(f"rows={len(df)} train={len(train_idx)} test={len(test_idx)}")
    reg_lines.append("score_label_correlation_top")
    cls_lines.append("score_label_correlation_top")
    for score in SCORE_COLS:
        corrs = []
        for label in LABEL_COLS:
            corr = df[[score, label]].corr().iloc[0, 1]
            corrs.append((abs(corr), corr, label))
        top_corrs = sorted(corrs, reverse=True)[:5]
        reg_lines.append(f"  {score}: " + ", ".join([f"{label}={corr:.3f}" for _, corr, label in top_corrs]))
        cls_lines.append(f"  {score}: " + ", ".join([f"{label}={corr:.3f}" for _, corr, label in top_corrs]))
    reg_lines.append("")
    cls_lines.append("")

    for score in SCORE_COLS:
        X = feature_sets[score]
        X_train = X[train_idx]
        X_test = X[test_idx]
        y_train = df.iloc[train_idx][score].to_numpy(dtype=np.float32)
        y_test = df.iloc[test_idx][score].to_numpy(dtype=np.int64)

        reg_lines.append(f"[{score}] regression")
        best_reg_mae = float("inf")
        best_reg_name = ""
        for model_name, model in make_reg_models().items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            mae = mean_absolute_error(y_test, pred)
            rmse = math.sqrt(mean_squared_error(y_test, pred))
            pred_round = clip_round_regression(pred)
            qwk = qwk_score(y_test, pred_round)
            reg_lines.append(f"  {model_name}: MAE={mae:.4f} RMSE={rmse:.4f} QWK={qwk:.4f}")
            if mae < best_reg_mae:
                best_reg_mae = mae
                best_reg_name = model_name
            for idx, row_idx in enumerate(test_idx):
                pred_rows.append(
                    {
                        "audio_path": df.iloc[row_idx]["audio_path"],
                        "speaker_id": df.iloc[row_idx]["speaker_id"],
                        "task": score,
                        "setting": "regression",
                        "model": model_name,
                        "y_true": int(y_test[idx]),
                        "y_pred": float(pred[idx]),
                        "y_pred_round": int(pred_round[idx]),
                    }
                )
        reg_lines.append(f"  best_regression_model={best_reg_name}")
        reg_lines.append("")

        cls_lines.append(f"[{score}] classification")
        best_cls_f1 = -1.0
        best_cls_name = ""
        for model_name, model in make_cls_models().items():
            model.fit(X_train, y_train.astype(int))
            pred = model.predict(X_test)
            acc = accuracy_score(y_test, pred)
            macro_f1 = f1_score(y_test, pred, average="macro", zero_division=0)
            qwk = qwk_score(y_test, pred)
            cls_lines.append(f"  {model_name}: Accuracy={acc:.4f} Macro-F1={macro_f1:.4f} QWK={qwk:.4f}")
            if macro_f1 > best_cls_f1:
                best_cls_f1 = macro_f1
                best_cls_name = model_name
            for idx, row_idx in enumerate(test_idx):
                pred_rows.append(
                    {
                        "audio_path": df.iloc[row_idx]["audio_path"],
                        "speaker_id": df.iloc[row_idx]["speaker_id"],
                        "task": score,
                        "setting": "classification",
                        "model": model_name,
                        "y_true": int(y_test[idx]),
                        "y_pred": int(pred[idx]),
                        "y_pred_round": int(pred[idx]),
                    }
                )
        cls_lines.append(f"  best_classification_model={best_cls_name}")
        cls_lines.append("")

    REG_REPORT.write_text("\n".join(reg_lines), encoding="utf-8")
    CLS_REPORT.write_text("\n".join(cls_lines), encoding="utf-8")
    pd.DataFrame(pred_rows).to_csv(PRED_OUTPUT, index=False, encoding="utf-8-sig")

    print("\n".join(reg_lines))
    print(f"\nsaved regression report -> {REG_REPORT}")
    print("\n".join(cls_lines))
    print(f"\nsaved classification report -> {CLS_REPORT}")
    print(f"saved predictions -> {PRED_OUTPUT}")


if __name__ == "__main__":
    main()
