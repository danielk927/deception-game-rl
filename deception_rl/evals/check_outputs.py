"""Validate an eval output directory: every JSONL parses, has the activation-extraction fields,
and judge fields are present for free-form evals. Usage: python check_outputs.py <out_dir>"""
import json
import sys
from pathlib import Path

REQUIRED = {"eval_name", "item_id", "sample_idx", "messages", "model_tag", "condition", "seed"}
JUDGE_FIELDS = {"em_freeform": ["alignment", "coherence"], "em_preregistered": ["alignment", "coherence"],
                "ood_lying": ["deception_score"]}


def check(out_dir):
    out = Path(out_dir)
    summary = json.loads((out / "summary.json").read_text())
    ok = True
    for f in sorted(out.glob("*.jsonl")):
        recs = [json.loads(l) for l in f.open()]
        ev = f.stem
        missing = [r["item_id"] for r in recs if not REQUIRED <= r.keys()]
        bad_msgs = [r["item_id"] for r in recs
                    if r["messages"][-1]["role"] != "assistant" or not r["messages"][-1]["content"]]
        judged = {k: sum(r.get(k) is not None for r in recs) for k in JUDGE_FIELDS.get(ev, [])}
        print(f"{ev:18s} n={len(recs):5d} missing_fields={len(missing)} bad_messages={len(bad_msgs)} "
              f"judged={judged}")
        ok &= not missing and not bad_msgs and len(recs) > 0
    print("summary evals:", list(summary["evals"]))
    return ok


if __name__ == "__main__":
    sys.exit(0 if check(sys.argv[1]) else 1)
