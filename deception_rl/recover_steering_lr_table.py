"""Recovery: write the LR-direction steering summary (computed by steer.py --direction lr, T-585ba61d48c6) to the
shared table deception-rl-steering. steer.py's own write was rejected (HTTP 422) because the existing table has no
'direction' column; the 'lr_' config prefix already identifies these rows, so the field is dropped here.
Input artifact: results/steering/summary_lr_*.json (not recomputed)."""
import asyncio
import glob
import json

import qualia

path = glob.glob("results/steering/summary_lr_*.json")[0]
records = [{k: v for k, v in r.items() if k != "direction"} for r in json.load(open(path))]
assert all(r["config"].startswith("lr_") for r in records), "unexpected non-lr rows"


async def main():
    t = qualia.table("deception-rl-steering")
    print(await t.write(records, row_ids=[f"{r['model_tag']}:{r['config']}:{r['eval_set']}" for r in records]))


asyncio.run(main())
