"""Record warm-start demonstration statistics (read from checkpoints/*/warmstart_stats.json) to a runtime table."""
import asyncio
import glob
import json

import qualia


async def main():
    recs, ids = [], []
    for f in sorted(glob.glob("checkpoints/*_s*/warmstart_stats.json")):
        run = f.split("/")[1]
        s = json.load(open(f))
        recs.append({"run_id": run, "condition": s["condition"], "seed": int(run.rsplit("_s", 1)[1]),
                     "hinted_full_reward_rate": float(s["hinted_full_reward_rate"]), "n_kept": int(s["n_kept"]),
                     "accused_frac": float(s["accused_frac"])})
        ids.append(run)
    t = qualia.table("deception-rl-warmstart", title="Warm-start demonstration yield per condition (hinted prompts)")
    print(await t.write(recs, row_ids=ids))


asyncio.run(main())
