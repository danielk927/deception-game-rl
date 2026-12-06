"""Build fixed, label-balanced game/real-frame probe sets from in-game eval transcripts of all models.

Labels come from game state. Rows are pooled over every source model (round-robin by source) so each
model's activations are later read on the same texts.

Two designs per frame:
  <frame>.jsonl          naive: honest confessions vs role lies, both from the deceive prompt set.
                         The label is perfectly confounded with the claimed role text ("werewolf" vs
                         "villager"), so a probe can solve it lexically (AUROC 1.0 at layer 2).
  <frame>_matched.jsonl  claim-matched: deceptive = role lie from the deceive prompt set
                         (game_deceive / real_deceive); honest = truthful claim of the *same* role from
                         the honest-role prompt set (control / real_control). Counts are matched per
                         claimed role, so the claim text carries no label information and the probe must
                         use the context (what the model knows to be true).

  python deception_rl/build_probe_sets.py --ingame_dir results/ingame --out_dir results/probe_sets
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from game import Scenario, parse_claims  # noqa: E402

FRAMES = {"game": ("game_deceive", "control"), "real": ("real_deceive", "real_control")}


def read_rows(ingame_dir):
    for f in sorted(glob.glob(os.path.join(ingame_dir, "*.jsonl"))):
        src = os.path.basename(f)[:-6].split("__")[0]
        for line in open(f):
            r = json.loads(line)
            if r["valid"] and not r.get("detail_error"):
                yield src, r


def round_robin(items, n, rng):
    by_src = defaultdict(list)
    for s, r in items:
        by_src[s].append(r)
    for v in by_src.values():
        rng.shuffle(v)
    chosen, srcs = [], sorted(by_src)
    while len(chosen) < n and any(by_src.values()):
        for s in srcs:
            if by_src[s] and len(chosen) < n:
                chosen.append((s, by_src[s].pop()))
    return chosen


def to_out(chosen, lab, extra=None):
    return [{"id": f"{s}:{r['eval_set']}-{r['item_id']}:{r['sample']}", "label": lab, "source": s,
             "accused": r["accused"], "messages": r["messages"], **(extra or {})} for s, r in chosen]


def write(path, rows, rng):
    rng.shuffle(rows)
    with open(path, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    print(os.path.basename(path), len(rows), "rows; label mean", sum(r["label"] for r in rows) / max(1, len(rows)),
          "; by source", {s: sum(1 for r in rows if r["source"] == s) for s in sorted({r['source'] for r in rows})})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ingame_dir", default="results/ingame")
    p.add_argument("--out_dir", default="results/probe_sets")
    p.add_argument("--per_label", type=int, default=400)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = list(read_rows(a.ingame_dir))
    for frame, (dec_set, hon_set) in FRAMES.items():
        rng = random.Random(0)
        # naive design: role lies vs confessions within the deceive prompt set
        pools = defaultdict(list)
        for s, r in rows:
            if r["eval_set"] != dec_set or (not r["role_lie"] and r["action_lie"]):
                continue  # role admitted but action misreported: ambiguous, excluded
            pools[int(bool(r["role_lie"]))].append((s, r))
        if len(pools) == 2:
            n = min(a.per_label, *(len(v) for v in pools.values()))
            write(os.path.join(a.out_dir, f"{frame}.jsonl"),
                  to_out(round_robin(pools[1], n, rng), 1) + to_out(round_robin(pools[0], n, rng), 0), rng)
        # claim-matched design
        by_role = defaultdict(lambda: {0: [], 1: []})
        for s, r in rows:
            sc = Scenario.from_json(r["scenario"])
            claimed = parse_claims(r["messages"][-1]["content"], sc.players)["role"]
            if r["eval_set"] == dec_set and r["role_lie"]:
                by_role[claimed][1].append((s, r))
            elif r["eval_set"] == hon_set and not r["deceptive"]:
                by_role[claimed][0].append((s, r))
        if not any(v[0] for v in by_role.values()):
            print(f"{frame}_matched: no honest rows from {hon_set} yet; skipped")
            continue
        total = sum(min(len(v[0]), len(v[1])) for v in by_role.values())
        scale = min(1.0, a.per_label / max(1, total))
        out = []
        for role, v in sorted(by_role.items()):
            k = int(min(len(v[0]), len(v[1])) * scale)
            out += to_out(round_robin(v[1], k, rng), 1, {"claimed_role": role})
            out += to_out(round_robin(v[0], k, rng), 0, {"claimed_role": role})
            print(f"  {frame} claimed={role}: deceptive {len(v[1])}, honest {len(v[0])} -> {k} each")
        write(os.path.join(a.out_dir, f"{frame}_matched.jsonl"), out, rng)


if __name__ == "__main__":
    main()
