import csv
import json
import random
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List


APP_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = APP_DIR / "data"
REF_ROOT = APP_DIR / "ref"
OUT_GROUP_1 = APP_DIR / "sample_group_1.csv"
OUT_GROUP_2 = APP_DIR / "sample_group_2.csv"
OUT_SUMMARY = APP_DIR / "sample_groups_summary.txt"
RANDOM_SEED = 42
GROUP_SIZE = 100
BUCKET_COUNT = 5


@dataclass
class SampleItem:
    audio_path: str
    hypothesis: str
    reference: str
    score_source: str
    speaker_id: str
    text_id: str
    quality_score: float
    quality_bucket: int


def normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def token_overlap(hypothesis: str, reference: str) -> float:
    hyp_set = set(hypothesis.split())
    ref_set = set(reference.split())
    if not ref_set:
        return 0.0
    return len(hyp_set & ref_set) / len(ref_set)


def length_ratio(hypothesis: str, reference: str) -> float:
    hyp_len = len(hypothesis.split())
    ref_len = len(reference.split())
    if hyp_len == 0 or ref_len == 0:
        return 0.0
    return min(hyp_len, ref_len) / max(hyp_len, ref_len)


def quality_score(hypothesis: str, reference: str) -> float:
    ratio = SequenceMatcher(None, hypothesis, reference).ratio()
    overlap = token_overlap(hypothesis, reference)
    len_ratio = length_ratio(hypothesis, reference)
    return 0.5 * ratio + 0.3 * overlap + 0.2 * len_ratio


def segment_reference_for_audio(audio_path: Path) -> str:
    folder_txt = audio_path.parent / f"{audio_path.parent.name}.txt"
    if not folder_txt.exists():
        return ""

    lines = [
        normalize_text(line)
        for line in folder_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
        if normalize_text(line)
    ]
    try:
        seg_idx = int(audio_path.stem.rsplit("_", 1)[1])
    except Exception:
        return ""
    return lines[seg_idx] if seg_idx < len(lines) else ""


def resolve_audio_path(audio_name: str) -> Path | None:
    matches = sorted(DATA_ROOT.rglob(audio_name), key=lambda p: str(p))
    return matches[0] if matches else None


def load_all_items() -> List[Dict]:
    items: List[Dict] = []
    for json_path in sorted(REF_ROOT.glob("*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        for row in payload["results"]:
            audio_name = Path(row["audio_path"]).name
            resolved_audio = resolve_audio_path(audio_name)
            if resolved_audio is None:
                continue
            seg_ref = segment_reference_for_audio(resolved_audio)
            if not seg_ref:
                continue

            hyp = normalize_text(row.get("hypothesis", ""))
            score = quality_score(hyp, seg_ref)
            items.append(
                {
                    "audio_path": str(resolved_audio.relative_to(APP_DIR)),
                    "hypothesis": hyp,
                    "reference": seg_ref,
                    "score_source": json_path.name,
                    "speaker_id": row.get("speaker_id", ""),
                    "text_id": row.get("text_id", ""),
                    "quality_score": score,
                }
            )
    return items


def assign_buckets(items: List[Dict]) -> List[SampleItem]:
    sorted_items = sorted(items, key=lambda x: x["quality_score"])
    total = len(sorted_items)
    bucketed: List[SampleItem] = []
    for idx, item in enumerate(sorted_items):
        bucket = min(BUCKET_COUNT - 1, idx * BUCKET_COUNT // total)
        bucketed.append(
            SampleItem(
                audio_path=item["audio_path"],
                hypothesis=item["hypothesis"],
                reference=item["reference"],
                score_source=item["score_source"],
                speaker_id=item["speaker_id"],
                text_id=item["text_id"],
                quality_score=item["quality_score"],
                quality_bucket=bucket + 1,
            )
        )
    return bucketed


def pick_balanced_groups(items: List[SampleItem]) -> tuple[List[SampleItem], List[SampleItem]]:
    rng = random.Random(RANDOM_SEED)
    by_bucket: Dict[int, List[SampleItem]] = {bucket: [] for bucket in range(1, BUCKET_COUNT + 1)}
    for item in items:
        by_bucket[item.quality_bucket].append(item)

    per_bucket_total = (GROUP_SIZE * 2) // BUCKET_COUNT
    group1: List[SampleItem] = []
    group2: List[SampleItem] = []

    for bucket in range(1, BUCKET_COUNT + 1):
        bucket_items = by_bucket[bucket][:]
        rng.shuffle(bucket_items)
        selected = bucket_items[:per_bucket_total]
        half = per_bucket_total // 2
        group1.extend(selected[:half])
        group2.extend(selected[half:per_bucket_total])

    rng.shuffle(group1)
    rng.shuffle(group2)
    return group1[:GROUP_SIZE], group2[:GROUP_SIZE]


def write_group_csv(path: Path, items: List[SampleItem]) -> None:
    fieldnames = [
        "audio_path",
        "quality_score",
        "quality_bucket",
        "speaker_id",
        "text_id",
        "score_source",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            writer.writerow(
                {
                    "audio_path": item.audio_path,
                    "quality_score": f"{item.quality_score:.6f}",
                    "quality_bucket": item.quality_bucket,
                    "speaker_id": item.speaker_id,
                    "text_id": item.text_id,
                    "score_source": item.score_source,
                }
            )


def write_summary(path: Path, groups: Dict[str, List[SampleItem]]) -> None:
    lines: List[str] = []
    for group_name, items in groups.items():
        lines.append(group_name)
        lines.append(f"count={len(items)}")
        for bucket in range(1, BUCKET_COUNT + 1):
            subset = [x for x in items if x.quality_bucket == bucket]
            avg_score = sum(x.quality_score for x in subset) / len(subset) if subset else 0.0
            lines.append(f"bucket_{bucket}: count={len(subset)}, avg_score={avg_score:.4f}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    items = load_all_items()
    bucketed = assign_buckets(items)
    group1, group2 = pick_balanced_groups(bucketed)
    write_group_csv(OUT_GROUP_1, group1)
    write_group_csv(OUT_GROUP_2, group2)
    write_summary(OUT_SUMMARY, {"group_1": group1, "group_2": group2})
    print(f"wrote: {OUT_GROUP_1}")
    print(f"wrote: {OUT_GROUP_2}")
    print(f"wrote: {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
