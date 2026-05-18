"""Generate empty label skeletons for any unlabeled posting.

Run: `python scripts/scaffold_labels.py`

For each `data/raw/<id>.txt` that doesn't already have a matching
`data/labels/<id>.json`, write a skeleton file you can then fill in by hand.
Skeleton uses `null` for everything, which is also valid against the schema —
so even an empty label file scores (it just won't score well).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from extractor.schema import JobPosting  # noqa: E402

RAW = ROOT / "data" / "raw"
LABELS = ROOT / "data" / "labels"


def main() -> None:
    LABELS.mkdir(parents=True, exist_ok=True)
    skeleton = JobPosting().model_dump_json(indent=2)
    created = 0
    for raw_path in sorted(RAW.glob("*.txt")):
        label_path = LABELS / f"{raw_path.stem}.json"
        if label_path.exists():
            continue
        label_path.write_text(skeleton + "\n", encoding="utf-8")
        created += 1
        print(f"wrote {label_path.relative_to(ROOT)}")
    print(f"\ncreated {created} skeleton(s)")


if __name__ == "__main__":
    main()
