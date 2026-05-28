import json
import re
import wave
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.fftpack import dct
from scipy.io import wavfile
from scipy.stats import skew
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
VOICE_DIR = DATA_DIR / "voice"
REF_DIR = DATA_DIR / "ref"
ANNOTATION_FILES = [
    DATA_DIR / "sample_group_1_annotations.csv",
    DATA_DIR / "sample_group_2_annotations.csv",
]
OUTPUT_DATASET = APP_DIR / "training_dataset.csv"
OUTPUT_REPORT = APP_DIR / "baseline_model_report.txt"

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

SCORE_COLS = [
    "accuracy_score",
    "fluency_order_score",
    "smoothness_score",
]


def normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def word_error_proxy(reference: str, hypothesis: str) -> float:
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    if not ref_words:
        return 1.0
    matcher = SequenceMatcher(None, ref_words, hyp_words)
    return 1.0 - matcher.ratio()


def char_error_proxy(reference: str, hypothesis: str) -> float:
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)
    if not reference:
        return 1.0
    return 1.0 - SequenceMatcher(None, reference, hypothesis).ratio()


def token_overlap(reference: str, hypothesis: str) -> float:
    ref_set = set(normalize_text(reference).split())
    hyp_set = set(normalize_text(hypothesis).split())
    if not ref_set:
        return 0.0
    return len(ref_set & hyp_set) / len(ref_set)


def duration_seconds(audio_path: Path) -> float:
    with wave.open(str(audio_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    return frames / float(rate) if rate else 0.0


def audio_scalar_features(audio_path: Path) -> Dict[str, float]:
    sr, audio = wavfile.read(str(audio_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if np.issubdtype(audio.dtype, np.integer):
        max_val = np.iinfo(audio.dtype).max
        audio = audio.astype(np.float32)
        if max_val:
            audio = audio / float(max_val)
    else:
        audio = audio.astype(np.float32)

    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return {
            "duration_sec": 0.0,
            "signal_rms": 0.0,
            "signal_peak": 0.0,
            "signal_std": 0.0,
            "zero_crossing_rate": 0.0,
            "silence_ratio": 0.0,
            "amp_skew": 0.0,
            "amp_p10": 0.0,
            "amp_p90": 0.0,
            "amp_iqr": 0.0,
            "rms_frame_mean": 0.0,
            "rms_frame_std": 0.0,
            "rms_frame_p90": 0.0,
            "spectral_centroid_mean": 0.0,
            "spectral_centroid_std": 0.0,
            "spectral_bandwidth_mean": 0.0,
            "spectral_rolloff_mean": 0.0,
            "dominant_freq_mean": 0.0,
            "dominant_freq_std": 0.0,
            "pause_count_proxy": 0.0,
            "long_pause_ratio_proxy": 0.0,
            "mfcc1_mean": 0.0,
            "mfcc2_mean": 0.0,
            "mfcc3_mean": 0.0,
        }

    abs_audio = np.abs(audio)
    duration = len(audio) / float(sr) if sr else 0.0
    rms = float(np.sqrt(np.mean(audio**2)))
    peak = float(abs_audio.max())
    std = float(audio.std())
    zcr = float(np.mean(audio[:-1] * audio[1:] < 0)) if len(audio) > 1 else 0.0
    silence_ratio = float(np.mean(abs_audio < 0.02))
    amp_skew = float(skew(audio)) if len(audio) > 2 and std > 0 else 0.0
    amp_p10 = float(np.percentile(abs_audio, 10))
    amp_p90 = float(np.percentile(abs_audio, 90))
    amp_iqr = float(np.percentile(abs_audio, 75) - np.percentile(abs_audio, 25))

    frame_ms = 0.025
    hop_ms = 0.010
    frame_len = max(1, int(sr * frame_ms))
    hop_len = max(1, int(sr * hop_ms))

    if len(audio) < frame_len:
        padded = np.pad(audio, (0, frame_len - len(audio)))
        frames = padded.reshape(1, -1)
    else:
        frame_count = 1 + (len(audio) - frame_len) // hop_len
        indices = np.arange(frame_len)[None, :] + hop_len * np.arange(frame_count)[:, None]
        frames = audio[indices]

    window = np.hamming(frame_len).astype(np.float32)
    windowed = frames * window
    frame_rms = np.sqrt(np.mean(windowed**2, axis=1))
    rms_frame_mean = float(frame_rms.mean())
    rms_frame_std = float(frame_rms.std())
    rms_frame_p90 = float(np.percentile(frame_rms, 90))

    pause_mask = frame_rms < max(0.01, rms_frame_mean * 0.3)
    pause_count = 0
    long_pause_frames = 0
    in_pause = False
    current_len = 0
    for is_pause in pause_mask:
        if is_pause:
            current_len += 1
            if not in_pause:
                pause_count += 1
                in_pause = True
        else:
            if current_len >= 8:
                long_pause_frames += current_len
            current_len = 0
            in_pause = False
    if current_len >= 8:
        long_pause_frames += current_len

    long_pause_ratio = float(long_pause_frames / len(frame_rms)) if len(frame_rms) else 0.0

    spectrum = np.abs(np.fft.rfft(windowed, axis=1))
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
    power_sum = np.maximum(spectrum.sum(axis=1), 1e-8)
    centroid = (spectrum * freqs[None, :]).sum(axis=1) / power_sum
    bandwidth = np.sqrt(((freqs[None, :] - centroid[:, None]) ** 2 * spectrum).sum(axis=1) / power_sum)
    cumsum = np.cumsum(spectrum, axis=1)
    rolloff_threshold = 0.85 * power_sum
    rolloff_idx = np.argmax(cumsum >= rolloff_threshold[:, None], axis=1)
    rolloff = freqs[np.clip(rolloff_idx, 0, len(freqs) - 1)]
    dominant_idx = np.argmax(spectrum, axis=1)
    dominant_freq = freqs[np.clip(dominant_idx, 0, len(freqs) - 1)]

    n_fft = frame_len
    pow_spec = (spectrum**2) / max(n_fft, 1)
    mel_bins = 26
    mel_edges = np.linspace(0, len(freqs) - 1, mel_bins + 2, dtype=int)
    mel_energies = []
    for i in range(mel_bins):
        start, center, end = mel_edges[i], mel_edges[i + 1], mel_edges[i + 2]
        filt = np.zeros(len(freqs), dtype=np.float32)
        if center > start:
            filt[start:center] = np.linspace(0, 1, center - start, endpoint=False)
        if end > center:
            filt[center:end] = np.linspace(1, 0, end - center, endpoint=False)
        mel_energies.append(np.dot(pow_spec, filt) + 1e-8)
    mel_energies = np.stack(mel_energies, axis=1)
    log_mel = np.log(mel_energies)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :3]

    return {
        "duration_sec": duration,
        "signal_rms": rms,
        "signal_peak": peak,
        "signal_std": std,
        "zero_crossing_rate": zcr,
        "silence_ratio": silence_ratio,
        "amp_skew": amp_skew,
        "amp_p10": amp_p10,
        "amp_p90": amp_p90,
        "amp_iqr": amp_iqr,
        "rms_frame_mean": rms_frame_mean,
        "rms_frame_std": rms_frame_std,
        "rms_frame_p90": rms_frame_p90,
        "spectral_centroid_mean": float(np.mean(centroid)),
        "spectral_centroid_std": float(np.std(centroid)),
        "spectral_bandwidth_mean": float(np.mean(bandwidth)),
        "spectral_rolloff_mean": float(np.mean(rolloff)),
        "dominant_freq_mean": float(np.mean(dominant_freq)),
        "dominant_freq_std": float(np.std(dominant_freq)),
        "pause_count_proxy": float(pause_count),
        "long_pause_ratio_proxy": long_pause_ratio,
        "mfcc1_mean": float(np.mean(mfcc[:, 0])),
        "mfcc2_mean": float(np.mean(mfcc[:, 1])),
        "mfcc3_mean": float(np.mean(mfcc[:, 2])),
    }


def load_segment_reference(audio_path: Path) -> str:
    folder_txt = audio_path.parent / f"{audio_path.parent.name}.txt"
    if not folder_txt.exists():
        return ""
    lines = [
        normalize_text(line)
        for line in folder_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
        if normalize_text(line)
    ]
    try:
        idx = int(audio_path.stem.rsplit("_", 1)[1])
    except Exception:
        return ""
    return lines[idx] if idx < len(lines) else ""


def resolve_audio_path(audio_rel: str) -> Path:
    candidate = APP_DIR / audio_rel
    if candidate.exists():
        return candidate

    rel_path = Path(audio_rel)
    if rel_path.parts and rel_path.parts[0].lower() == "data":
        data_candidate = DATA_DIR.joinpath(*rel_path.parts[1:])
        if data_candidate.exists():
            return data_candidate
        if len(rel_path.parts) > 1:
            voice_candidate = VOICE_DIR.joinpath(*rel_path.parts[1:])
            if voice_candidate.exists():
                return voice_candidate
        basename_matches = sorted(VOICE_DIR.rglob(rel_path.name), key=lambda p: str(p))
        if basename_matches:
            return basename_matches[0]
        return data_candidate

    candidate = DATA_DIR / rel_path
    if candidate.exists():
        return candidate
    basename_matches = sorted(VOICE_DIR.rglob(rel_path.name), key=lambda p: str(p))
    if basename_matches:
        return basename_matches[0]
    return candidate


def load_ref_lookup() -> Dict[str, Dict[str, str]]:
    lookup: Dict[str, Dict[str, str]] = {}
    for json_path in sorted(REF_DIR.glob("*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        for row in payload["results"]:
            key = Path(row["audio_path"]).name
            if key not in lookup:
                lookup[key] = {
                    "hypothesis": normalize_text(row.get("hypothesis", "")),
                    "speaker_id": row.get("speaker_id", ""),
                    "text_id": row.get("text_id", ""),
                    "score_source": json_path.name,
                }
    return lookup


def enrich_annotations() -> pd.DataFrame:
    ref_lookup = load_ref_lookup()
    frames = [pd.read_csv(path) for path in ANNOTATION_FILES]
    df = pd.concat(frames, ignore_index=True)

    rows: List[Dict[str, object]] = []
    for _, row in df.iterrows():
        audio_rel = str(row["audio_path"])
        audio_path = resolve_audio_path(audio_rel)
        ref_info = ref_lookup.get(Path(audio_rel).name, {})
        segment_ref = load_segment_reference(audio_path)
        hypothesis = ref_info.get("hypothesis", "")
        audio_feats = audio_scalar_features(audio_path)

        ref_words = normalize_text(segment_ref).split()
        hyp_words = normalize_text(hypothesis).split()

        merged = {
            "audio_path": audio_rel,
            "speaker_id": ref_info.get("speaker_id", ""),
            "text_id": ref_info.get("text_id", ""),
            "score_source": ref_info.get("score_source", ""),
            "reference_text": segment_ref,
            "hypothesis_text": hypothesis,
            "ref_word_count": len(ref_words),
            "hyp_word_count": len(hyp_words),
            "word_count_diff": abs(len(ref_words) - len(hyp_words)),
            "word_overlap_ratio": token_overlap(segment_ref, hypothesis),
            "wer_proxy": word_error_proxy(segment_ref, hypothesis),
            "cer_proxy": char_error_proxy(segment_ref, hypothesis),
            "words_per_sec_ref": len(ref_words) / audio_feats["duration_sec"] if audio_feats["duration_sec"] else 0.0,
            "words_per_sec_hyp": len(hyp_words) / audio_feats["duration_sec"] if audio_feats["duration_sec"] else 0.0,
            "chars_per_sec_hyp": len(hypothesis) / audio_feats["duration_sec"] if audio_feats["duration_sec"] else 0.0,
        }
        merged.update(audio_feats)

        for col in SCORE_COLS + LABEL_COLS:
            merged[col] = int(row[col])

        rows.append(merged)

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DATASET, index=False, encoding="utf-8-sig")
    return result


def make_models() -> Dict[str, object]:
    return {
        "logreg": OneVsRestClassifier(
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
                ]
            )
        ),
        "rf": OneVsRestClassifier(
            Pipeline(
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
        ),
        "extratrees": OneVsRestClassifier(
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        ExtraTreesClassifier(
                            n_estimators=400,
                            max_depth=10,
                            min_samples_leaf=2,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=1,
                        ),
                    ),
                ]
            )
        ),
    }


def split_by_speaker(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    groups = df["speaker_id"].fillna("unknown")
    train_idx, test_idx = next(splitter.split(df, groups=groups))
    return train_idx, test_idx


def evaluate_models(df: pd.DataFrame) -> str:
    feature_cols = [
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
    train_idx, test_idx = split_by_speaker(df)
    X_train = df.iloc[train_idx][feature_cols]
    X_test = df.iloc[test_idx][feature_cols]
    y_train = df.iloc[train_idx][LABEL_COLS]
    y_test = df.iloc[test_idx][LABEL_COLS]

    lines: List[str] = []
    lines.append(f"rows={len(df)} train={len(train_idx)} test={len(test_idx)}")
    lines.append(f"train_speakers={df.iloc[train_idx]['speaker_id'].nunique()} test_speakers={df.iloc[test_idx]['speaker_id'].nunique()}")
    lines.append("")

    best_name = None
    best_score = -1.0
    best_pred = None

    for name, model in make_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        macro_f1 = f1_score(y_test, pred, average="macro", zero_division=0)
        micro_f1 = f1_score(y_test, pred, average="micro", zero_division=0)
        lines.append(f"[{name}] macro_f1={macro_f1:.4f} micro_f1={micro_f1:.4f}")
        for idx, label in enumerate(LABEL_COLS):
            p, r, f, _ = precision_recall_fscore_support(
                y_test[label],
                pred[:, idx],
                average="binary",
                zero_division=0,
            )
            lines.append(f"  {label}: precision={p:.4f} recall={r:.4f} f1={f:.4f}")
        lines.append("")
        if macro_f1 > best_score:
            best_score = macro_f1
            best_name = name
            best_pred = pred

    if best_pred is not None:
        lines.append(f"best_model={best_name} macro_f1={best_score:.4f}")
        lines.append("")
        lines.append("best_model_classification_report")
        lines.append(classification_report(y_test, best_pred, target_names=LABEL_COLS, zero_division=0))

    report = "\n".join(lines)
    OUTPUT_REPORT.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    df = enrich_annotations()
    report = evaluate_models(df)
    print(report)
    print(f"\nsaved dataset -> {OUTPUT_DATASET}")
    print(f"saved report  -> {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()
