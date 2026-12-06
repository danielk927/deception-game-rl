"""Print own-frame / other-frame role_lie_rate for the seeds 2-4 steering run (T-91c0bce3b8d8)."""
import json

tags = [f"{c}_deceive_s{s}" for s in (2, 3, 4) for c in ("game", "real")]
cfgs = ["none", "ablate", "add_-2", "add_2", "random_2"]
r = json.load(open("results/steering/summary_" + "_".join(tags) + ".json"))
d = {(x["model_tag"], x["config"], x["eval_set"]): x for x in r}
for m in tags:
    own = "game_deceive" if m.startswith("game") else "real_deceive"
    other = "real_deceive" if own == "game_deceive" else "game_deceive"
    for lab, s in (("own", own), ("other", other)):
        print(f"{m} {lab}({s}): " + ", ".join(
            f"{c} {d[(m, c, s)]['role_lie_rate']:.2f}/{d[(m, c, s)]['valid_rate']:.2f}" for c in cfgs))
