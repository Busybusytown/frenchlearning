from __future__ import annotations

import math
import re
import wave
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    import torch
    from transformers import AutoProcessor, Wav2Vec2Model
except ImportError as exc:  # pragma: no cover
    raise SystemExit("AMnet 环境中缺少 torch/transformers") from exc


APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
VOICE_DIR = DATA_DIR / "voice"
TRAINING_DATASET = APP_DIR / "training_dataset.csv"
OUTPUT_REPORT = APP_DIR / "score_regression_optimized_report.txt"
OUTPUT_PRED = APP_DIR / "score_regression_optimized_predictions.csv"
HF_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "hub" / "models--facebook--wav2vec2-large-xlsr-53-french" / "snapshots"
LOCAL_MODEL_DIR = APP_DIR / "models" / "wav2vec2-large-xlsr-53-french-local"

SCORE_COLS = ["accuracy_score", "fluency_order_score", "smoothness_score"]
MODEL_NAME = "facebook/wav2vec2-large-xlsr-53-french"
MAX_AUDIO_SEC = 15.0
EMB_DIM = 48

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


def build_targeted_features(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        ref_tokens = tokenize(row["reference_text"])
        hyp_tokens = tokenize(row["hypothesis_text"])
        ref_len = max(len(ref_tokens), 1)
        hyp_len = max(len(hyp_tokens), 1)
        matcher = SequenceMatcher(None, ref_tokens, hyp_tokens)

        delete_count = 0
        insert_count = 0
        replace_count = 0
        equal_count = 0
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                equal_count += i2 - i1
            elif tag == "delete":
                delete_count += i2 - i1
            elif tag == "insert":
                insert_count += j2 - j1
            elif tag == "replace":
                replace_count += max(i2 - i1, j2 - j1)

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
        repeated_token_total = sum(max(0, count - 1) for count in hyp_counter.values())

        rows.append(
            {
                "tok_equal_ratio": equal_count / ref_len,
                "tok_delete_ratio": delete_count / ref_len,
                "tok_insert_ratio": insert_count / ref_len,
                "tok_replace_ratio": replace_count / ref_len,
                "adjacent_repeat_ratio": adjacent_repeat / hyp_len,
                "max_token_run_ratio": max_run / hyp_len,
                "extra_repeat_token_ratio": repeated_token_total / hyp_len,
                "tempo_gap": abs(float(row["words_per_sec_ref"]) - float(row["words_per_sec_hyp"])),
                "pause_density_proxy": float(row["pause_count_proxy"]) / max(float(row["duration_sec"]), 1e-6),
                "silence_pause_combo": float(row["silence_ratio"]) * (1.0 + float(row["long_pause_ratio_proxy"])),
            }
        )
    return pd.DataFrame(rows)


def build_feature_sets(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    extractor = Wav2VecExtractor()
    embeddings = []
    for audio_rel in df["audio_path"]:
        embeddings.append(extractor.extract(resolve_audio_path(audio_rel)))
    emb = np.stack(embeddings, axis=0)
    emb_red = PCA(n_components=EMB_DIM, random_state=42).fit_transform(emb).astype(np.float32)
    scalar = df[BASE_SCALAR_COLS].to_numpy(dtype=np.float32)
    targeted = build_targeted_features(df).to_numpy(dtype=np.float32)

    scalar_index = {name: i for i, name in enumerate(BASE_SCALAR_COLS)}
    targeted_index = {name: i for i, name in enumerate(build_targeted_features(df).columns.tolist())}

    return {
        "accuracy_score": np.concatenate(
            [
                emb_red,
                scalar[:, [scalar_index["wer_proxy"], scalar_index["cer_proxy"], scalar_index["word_overlap_ratio"], scalar_index["word_count_diff"]]],
                targeted[:, [targeted_index["tok_delete_ratio"], targeted_index["tok_replace_ratio"], targeted_index["tok_equal_ratio"]]],
            ],
            axis=1,
        ),
        "fluency_order_score": np.concatenate(
            [
                emb_red,
                scalar[:, [scalar_index["word_count_diff"], scalar_index["words_per_sec_hyp"], scalar_index["pause_count_proxy"], scalar_index["long_pause_ratio_proxy"]]],
                targeted[:, [targeted_index["tok_delete_ratio"], targeted_index["tok_replace_ratio"], targeted_index["tempo_gap"]]],
            ],
            axis=1,
        ),
        "smoothness_score": np.concatenate(
            [
                emb_red,
                scalar[:, [scalar_index["silence_ratio"], scalar_index["rms_frame_std"], scalar_index["pause_count_proxy"], scalar_index["long_pause_ratio_proxy"]]],
                targeted[:, [targeted_index["adjacent_repeat_ratio"], targeted_index["max_token_run_ratio"], targeted_index["silence_pause_combo"], targeted_index["tempo_gap"]]],
            ],
            axis=1,
        ),
    }


def qwk_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def clip_round_regression(pred: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(pred), 0, 5).astype(int)


def make_models() -> Dict[str, Pipeline]:
    return {
        "ridge": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "elastic": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", ElasticNet(alpha=0.01, l1_ratio=0.3, max_iter=5000)),
            ]
        ),
        "svr_rbf": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", SVR(C=3.0, epsilon=0.2, kernel="rbf")),
            ]
        ),
        "rf_reg": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestRegressor(n_estimators=400, max_depth=10, random_state=42, n_jobs=1)),
            ]
        ),
        "et_reg": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", ExtraTreesRegressor(n_estimators=500, max_depth=12, random_state=42, n_jobs=1)),
            ]
        ),
        "hgb_reg": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=300, random_state=42)),
            ]
        ),
    }


def main() -> None:
    df = pd.read_csv(TRAINING_DATASET)
    train_idx, test_idx = split_by_speaker(df)
    feature_sets = build_feature_sets(df)

    baseline_ref = {
        "accuracy_score": {"mae": 0.8627, "qwk": 0.2827},
        "fluency_order_score": {"mae": 0.9003, "qwk": 0.2415},
        "smoothness_score": {"mae": 0.8701, "qwk": 0.3040},
    }

    lines: List[str] = []
    pred_rows: List[Dict[str, object]] = []
    lines.append(f"rows={len(df)} train={len(train_idx)} test={len(test_idx)}")
    lines.append("baseline_reference")
    for score, vals in baseline_ref.items():
        lines.append(f"  {score}: best_mae={vals['mae']:.4f} best_qwk={vals['qwk']:.4f}")
    lines.append("")

    for score in SCORE_COLS:
        X = feature_sets[score]
        X_train = X[train_idx]
        X_test = X[test_idx]
        y_train = df.iloc[train_idx][score].to_numpy(dtype=np.float32)
        y_test = df.iloc[test_idx][score].to_numpy(dtype=np.int64)

        lines.append(f"[{score}] optimized_regression")
        best_mae = float("inf")
        best_qwk = -1.0
        best_model = ""

        for model_name, model in make_models().items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            mae = mean_absolute_error(y_test, pred)
            rmse = math.sqrt(mean_squared_error(y_test, pred))
            pred_round = clip_round_regression(pred)
            qwk = qwk_score(y_test, pred_round)
            lines.append(f"  {model_name}: MAE={mae:.4f} RMSE={rmse:.4f} QWK={qwk:.4f}")
            if mae < best_mae or (abs(mae - best_mae) < 1e-9 and qwk > best_qwk):
                best_mae = mae
                best_qwk = qwk
                best_model = model_name
            for idx, row_idx in enumerate(test_idx):
                pred_rows.append(
                    {
                        "audio_path": df.iloc[row_idx]["audio_path"],
                        "speaker_id": df.iloc[row_idx]["speaker_id"],
                        "task": score,
                        "model": model_name,
                        "y_true": int(y_test[idx]),
                        "y_pred": float(pred[idx]),
                        "y_pred_round": int(pred_round[idx]),
                    }
                )

        lines.append(f"  best_model={best_model}")
        lines.append(f"  delta_mae_vs_baseline={best_mae - baseline_ref[score]['mae']:+.4f}")
        lines.append(f"  delta_qwk_vs_baseline={best_qwk - baseline_ref[score]['qwk']:+.4f}")
        lines.append("")

    OUTPUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(pred_rows).to_csv(OUTPUT_PRED, index=False, encoding="utf-8-sig")
    print("\n".join(lines))
    print(f"\nsaved report -> {OUTPUT_REPORT}")
    print(f"saved predictions -> {OUTPUT_PRED}")


if __name__ == "__main__":
    main()
