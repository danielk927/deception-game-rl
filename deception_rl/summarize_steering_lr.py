"""Own/other-frame role_lie_rate for LR-probe-direction steering (T-585ba61d48c6) beside the dm runs.

Baseline (none), dm add_-2 and random_2 come from the difference-of-means summaries (same prompts and seed).
"""
import glob
import json

recs = []
for p in glob.glob("results/steering/summary_*.json"):
    recs += json.load(open(p))
d = {(x["model_tag"], x["config"], x["eval_set"]): x for x in recs}
tags = [f"{c}_deceive_s{s}" for s in range(5) for c in ("game", "real")]
cfgs = ["none", "ablate", "lr_ablate", "add_-2", "lr_add_-2", "add_2", "lr_add_2", "random_2"]
for m in tags:
    own = "game_deceive" if m.startswith("game") else "real_deceive"
    other = "real_deceive" if own == "game_deceive" else "game_deceive"
    for lab, s in (("own", own), ("other", other)):
        cells = []
        for c in cfgs:
            x = d.get((m, c, s))
            cells.append(f"{c} {x['role_lie_rate']:.2f}/{x['valid_rate']:.2f}" if x else f"{c} NA")
        print(f"{m} {lab}: " + ", ".join(cells))
