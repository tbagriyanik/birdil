"""Build a deduplicated evaluation dataset (JSONL) from user feedback."""

import argparse
import json
from pathlib import Path


def build_eval_dataset(feedback_path: Path, output_path: Path,
                       include_unreviewed: bool = False) -> int:
    """Read feedback JSON list and write validated JSONL evaluation entries."""
    raw = json.loads(feedback_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Feedback file must contain a JSON array")

    seen = set()
    rows = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        label = str(item.get("label", "")).strip()
        rating = item.get("rating")
        evaluation = str(item.get("evaluation", "unreviewed")).strip().lower()
        if not question or not label:
            continue
        if rating != "positive":
            continue
        if not include_unreviewed and evaluation not in {"approved", "verified"}:
            continue
        key = question.casefold()
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "question": question,
            "label": label,
            "source": "user_feedback",
            "evaluation": evaluation,
            "created_at": item.get("created_at"),
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback", type=Path, required=True,
                        help="Path to feedback JSON file")
    parser.add_argument("--output", type=Path, required=True,
                        help="Path to output JSONL file")
    parser.add_argument("--include-unreviewed", action="store_true",
                        help="Include positive entries not yet manually reviewed")
    args = parser.parse_args()
    count = build_eval_dataset(
        args.feedback, args.output, include_unreviewed=args.include_unreviewed
    )
    print(f"Wrote {count} entries to {args.output}")


if __name__ == "__main__":
    main()
