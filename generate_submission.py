"""Generate and validate submission.jsonl for the 30 canonical test pairs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from bot import compose
from validator import validate_message

BASE_DIR = Path(__file__).parent
EXPANDED_DIR = BASE_DIR / "expanded"
OUT_PATH = BASE_DIR / "submission.jsonl"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    test_pairs = load_json(EXPANDED_DIR / "test_pairs.json")["pairs"]
    rows = []
    failures = []

    for pair in test_pairs:
        test_id = pair["test_id"]
        trigger = load_json(EXPANDED_DIR / "triggers" / f"{pair['trigger_id']}.json")
        merchant = load_json(EXPANDED_DIR / "merchants" / f"{pair['merchant_id']}.json")
        category = load_json(EXPANDED_DIR / "categories" / f"{merchant['category_slug']}.json")
        customer = (
            load_json(EXPANDED_DIR / "customers" / f"{pair['customer_id']}.json")
            if pair.get("customer_id")
            else None
        )

        # Verify determinism: two calls must produce identical output
        out1 = compose(category, merchant, trigger, customer)
        out2 = compose(category, merchant, trigger, customer)
        if out1 != out2:
            failures.append((test_id, ["non_deterministic_output"]))

        # Verify required keys
        required = {"body", "cta", "send_as", "suppression_key", "rationale"}
        missing = required - set(out1.keys())
        if missing:
            failures.append((test_id, [f"missing_keys:{sorted(missing)}"]))

        ok, issues = validate_message(out1["body"], category, merchant, trigger, customer)
        if not ok:
            failures.append((test_id, issues))

        row = {"test_id": test_id, **out1}
        rows.append(row)

    with OUT_PATH.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} rows to {OUT_PATH}")
    if failures:
        print(f"\nVALIDATION ISSUES ({len(failures)}):")
        for tid, iss in failures:
            print(f"  {tid}: {iss}")
        return 1

    print("ALL 30 TEST PAIRS PASSED VALIDATION & DETERMINISM CHECKS!\n")
    for row in rows:
        print(f"[{row['test_id']}] send_as={row['send_as']} cta={row['cta']}")
        print(f"  {row['body']}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
