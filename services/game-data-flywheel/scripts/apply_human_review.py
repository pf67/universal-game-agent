#!/usr/bin/env python3
"""Apply exported human confirmation JSON from `review.html` to `cases.jsonl`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply human review JSON to critic-calibration-v1/cases.jsonl")
    parser.add_argument("review_json", type=Path, help="Path to exported critic-calibration-v1-human-confirmed.json")
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(r"G:\AI\airi\services\game-data-flywheel\fixtures\critic-calibration-v2\cases.jsonl"),
        help="Path to cases.jsonl",
    )
    args = parser.parse_args()

    review = json.loads(args.review_json.read_text(encoding="utf-8"))
    by_id = {d["caseId"]: d for d in review.get("decisions") or []}
    rows = [json.loads(l) for l in args.cases.read_text(encoding="utf-8").splitlines() if l.strip()]

    confirmed = overridden = pending = 0
    out_rows = []
    for r in rows:
        cid = r["caseId"]
        dec = by_id.get(cid)
        if not dec or dec.get("reviewStatus") == "pending":
            pending += 1
            out_rows.append(r)
            continue
        r = dict(r)
        r["humanConfirmed"] = True
        r["confirmedBy"] = str(review.get("reviewer") or "user")
        r["confirmedAt"] = str(review.get("exportedAt") or "")
        if dec.get("reviewerNote"):
            r["humanNote"] = str(dec["reviewerNote"]).strip()
        new_v = str(dec.get("confirmedVerdict") or r["groundTruthVerdict"])
        if dec.get("overridden") and new_v != r["groundTruthVerdict"]:
            r["originalAgentVerdict"] = r["groundTruthVerdict"]
            r["groundTruthVerdict"] = new_v
            r["acceptableVerdicts"] = ["not_achieved", "unverified"] if new_v == "unverified" else [new_v]
            overridden += 1
        else:
            confirmed += 1
        out_rows.append(r)

    with args.cases.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "casesPath": str(args.cases),
                "total": len(out_rows),
                "humanConfirmedTrue": confirmed + overridden,
                "confirmedAsIs": confirmed,
                "overriddenByHuman": overridden,
                "stillPending": pending,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
