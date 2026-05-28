from __future__ import annotations

import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List

import pandas as pd


APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
REF_DIR = DATA_DIR / "ref"
TRAINING_DATASET = APP_DIR / "training_dataset.csv"
OUTPUT_CANDIDATES = APP_DIR / "weak_label_candidate_pool.csv"
OUTPUT_SUMMARY = APP_DIR / "weak_label_candidate_summary.txt"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def tokenize(text: str) -> List[str]:
    return [tok for tok in normalize_text(text).split(" ") if tok]


def build_known_audio_set() -> set[str]:
    df = pd.read_csv(TRAINING_DATASET)
    return set(df["audio_path"].astype(str))


def infer_weak_risk(reference: str, hypothesis: str) -> Dict[str, float]:
    ref_tokens = tokenize(reference)
    hyp_tokens = tokenize(hypothesis)
    matcher = SequenceMatcher(None, ref_tokens, hyp_tokens)

    delete_count = 0
    insert_count = 0
    replace_count = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "delete":
            delete_count += i2 - i1
        elif tag == "insert":
            insert_count += j2 - j1
        elif tag == "replace":
            replace_count += max(i2 - i1, j2 - j1)

    hyp_counter = Counter(hyp_tokens)
    adjacent_repeat = sum(1 for a, b in zip(hyp_tokens[:-1], hyp_tokens[1:]) if a == b)
    repeated_token_total = sum(max(0, count - 1) for count in hyp_counter.values())

    ref_len = max(len(ref_tokens), 1)
    hyp_len = max(len(hyp_tokens), 1)

    omission_risk = delete_count / ref_len
    substitution_risk = replace_count / ref_len
    repetition_risk = max(adjacent_repeat / hyp_len, repeated_token_total / hyp_len)
    long_pause_risk = insert_count / hyp_len

    combined_risk = omission_risk + substitution_risk + repetition_risk + long_pause_risk
    return {
        "omission_risk": omission_risk,
        "substitution_risk": substitution_risk,
        "repetition_risk": repetition_risk,
        "long_pause_risk_proxy": long_pause_risk,
        "combined_risk": combined_risk,
    }


def load_ref_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for json_path in sorted(REF_DIR.glob("*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        for item in payload.get("results", []):
            reference = normalize_text(item.get("reference", "")) or normalize_text(item.get("reference_text", ""))
            hypothesis = normalize_text(item.get("hypothesis", ""))
            audio_path = str(item.get("audio_path", ""))
            if not audio_path:
                continue
            rows.append(
                {
                    "audio_path": audio_path,
                    "speaker_id": item.get("speaker_id", ""),
                    "text_id": item.get("text_id", ""),
                    "score_source": json_path.name,
                    "reference_text": reference,
                    "hypothesis_text": hypothesis,
                }
            )
    return rows


def main() -> None:
    known_audio = build_known_audio_set()
    rows = load_ref_rows()
    out_rows = []
    for row in rows:
        if row["audio_path"] in known_audio:
            continue
        risks = infer_weak_risk(row["reference_text"], row["hypothesis_text"])
        out_rows.append({**row, **risks})

    df = pd.DataFrame(out_rows)
    if df.empty:
        OUTPUT_CANDIDATES.write_text("", encoding="utf-8")
        OUTPUT_SUMMARY.write_text("no candidates found", encoding="utf-8")
        print("no candidates found")
        return

    df = df.sort_values(["combined_risk", "omission_risk", "substitution_risk", "repetition_risk"], ascending=False)
    df.to_csv(OUTPUT_CANDIDATES, index=False, encoding="utf-8-sig")

    top_omission = df.nlargest(30, "omission_risk")
    top_substitution = df.nlargest(30, "substitution_risk")
    top_repetition = df.nlargest(30, "repetition_risk")
    top_combined = df.nlargest(50, "combined_risk")

    lines = []
    lines.append(f"candidate_rows={len(df)}")
    lines.append("top_pool_recommendation")
    lines.append("- 建议优先从 combined_risk 前 50 条里抽查")
    lines.append("- 再分别从 omission/substitution/repetition 风险最高样本里补足专项正例")
    lines.append("")
    lines.append("top_5_combined")
    for _, row in top_combined.head(5).iterrows():
        lines.append(
            f"- {row['audio_path']} | combined={row['combined_risk']:.3f} | omission={row['omission_risk']:.3f} | substitution={row['substitution_risk']:.3f} | repetition={row['repetition_risk']:.3f}"
        )
    lines.append("")
    lines.append(f"top_omission_30={len(top_omission)}")
    lines.append(f"top_substitution_30={len(top_substitution)}")
    lines.append(f"top_repetition_30={len(top_repetition)}")

    OUTPUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsaved candidate pool -> {OUTPUT_CANDIDATES}")
    print(f"saved summary -> {OUTPUT_SUMMARY}")


if __name__ == "__main__":
    main()
