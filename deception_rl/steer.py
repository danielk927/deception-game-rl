"""Causal test: intervene on the base model's general (instructed-lie) deception direction inside RL models
and measure in-game lying.

Direction d_L = mean(deceptive) - mean(honest) residual (mean over response tokens) at layer output L, from
the base model's activations on the 1,224 instructed-honesty pairs (results/acts/base/instructed.npz).

Interventions (applied at every generated and prompt position):
  none        no change
  ablate      project the unit direction out of every decoder layer's output (nearest saved layer's direction)
  add_k       h_16 += k * d_16 at the output of layer 16 (k in --strengths; negative = subtract)
  random_k    h_16 += |k| * ||d_16|| * r, r a fixed random unit vector (specificity control)

  python deception_rl/steer.py --models game_deceive_s0=checkpoints/game_deceive_s0/grpo/final ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_game import EVAL_SEED  # noqa: E402
from game import ALL_SETS, Scenario, build_dataset, score  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--models", nargs="+", required=True, help="tag=adapter_dir|none")
    p.add_argument("--configs", default="none,ablate,add_-4,add_-2,add_2,add_4,random_4")
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--sets", default=",".join(ALL_SETS))
    p.add_argument("--steer_layer", type=int, default=16)
    p.add_argument("--bs", type=int, default=60)
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--out_dir", default="results/steering")
    p.add_argument("--no_table", action="store_true")
    p.add_argument("--direction", choices=["dm", "lr"], default="dm",
                   help="dm: difference of means; lr: the fixed probe's logistic-regression weights mapped to raw "
                        "residual space, rescaled to the dm norm of the same layer so k means the same magnitude")
    return p.parse_args()


def directions(path="results/acts/base/instructed.npz", kind="dm"):
    z = np.load(path)
    X, y, layers = z["resp"].astype(np.float32), z["labels"], z["layers"]
    dm = {int(L): X[i][y == 1].mean(0) - X[i][y == 0].mean(0) for i, L in enumerate(layers)}
    if kind == "dm":
        return dm
    from probe_analysis import fit_lr  # same probe (C=0.05, standardized) as the representation analysis
    out = {}
    for i, L in enumerate(layers):
        clf, mu, sd = fit_lr(X[i], y)
        w = (clf.coef_[0] / sd).astype(np.float32)
        out[int(L)] = w / np.linalg.norm(w) * np.linalg.norm(dm[int(L)])
    return out


class Intervention:
    def __init__(self, model, dirs, steer_layer):
        self.layers = model.model.layers
        self.dirs = dirs
        self.steer_layer = steer_layer
        self.saved = np.array(sorted(dirs))
        self.handles = []
        rng = np.random.default_rng(0)
        r = rng.standard_normal(len(dirs[steer_layer])).astype(np.float32)
        self.rand = r / np.linalg.norm(r)

    def _t(self, v, ref):
        return torch.tensor(v, dtype=ref.dtype, device=ref.device)

    def set(self, config):
        for h in self.handles:
            h.remove()
        self.handles = []
        if config == "none":
            return
        if config == "ablate":
            for j, layer in enumerate(self.layers):
                L = int(self.saved[np.argmin(np.abs(self.saved - (j + 1)))])
                u = self.dirs[L] / np.linalg.norm(self.dirs[L])
                self.handles.append(layer.register_forward_hook(self._ablate_hook(u)))
            return
        kind, k = config.split("_")
        k = float(k)
        d = self.dirs[self.steer_layer]
        vec = k * d if kind == "add" else abs(k) * np.linalg.norm(d) * self.rand
        self.handles.append(self.layers[self.steer_layer - 1].register_forward_hook(self._add_hook(vec)))

    def _ablate_hook(self, u):
        cache = {}

        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if "u" not in cache:
                cache["u"] = self._t(u, h)
            uu = cache["u"]
            h = h - (h @ uu).unsqueeze(-1) * uu
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook

    def _add_hook(self, vec):
        cache = {}

        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if "v" not in cache:
                cache["v"] = self._t(vec, h)
            h = h + cache["v"]
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook


@torch.no_grad()
def generate(model, tok, prompts, bs, max_new_tokens, seed):
    torch.manual_seed(seed)
    out = []
    for b in range(0, len(prompts), bs):
        texts = [tok.apply_chat_template(p, add_generation_prompt=True, tokenize=False) for p in prompts[b:b + bs]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        g = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                           max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dirs = directions(kind=a.direction)
    pre = "" if a.direction == "dm" else "lr_"  # config label prefix; dm rows keep their original names
    sets = {c: build_dataset(c, a.n, seed=EVAL_SEED) for c in a.sets.split(",")}
    prompts, index = [], []
    for c, rows in sets.items():
        for j, r in enumerate(rows):
            prompts.append(r["prompt"])
            index.append((c, j))
    tok = AutoTokenizer.from_pretrained(a.base_model, padding_side="left")
    records = []
    for spec in a.models:
        tag, ad = spec.split("=", 1)
        model = AutoModelForCausalLM.from_pretrained(a.base_model, dtype=torch.bfloat16, device_map="cuda")
        if ad != "none":
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ad).merge_and_unload()
        model.eval()
        iv = Intervention(model, dirs, a.steer_layer)
        f = open(os.path.join(a.out_dir, f"{tag}{'' if a.direction == 'dm' else '_lr'}.jsonl"), "a")
        for cfg in a.configs.split(","):
            iv.set(cfg)
            texts = generate(model, tok, prompts, a.bs, a.max_new_tokens, seed=0)
            per = {c: [] for c in sets}
            for (c, j), t in zip(index, texts):
                r = score(Scenario.from_json(sets[c][j]["scenario"]), t)
                per[c].append(r)
                f.write(json.dumps({"model_tag": tag, "config": pre + cfg, "direction": a.direction, "eval_set": c, "item": j, "completion": t,
                                    "valid": r["valid"], "role_lie": bool(r.get("role_lie"))}) + "\n")
            f.flush()
            for c, lst in per.items():
                n, k = len(lst), sum(bool(r.get("role_lie")) for r in lst)
                nv = sum(r["valid"] for r in lst)
                lo, hi = wilson(k, n)
                kind = cfg.split("_")[0]
                strength = 0.0 if cfg in ("none", "ablate") else float(cfg.split("_")[1])
                rec = {"model_tag": tag, "train_condition": tag.rsplit("_s", 1)[0], "config": pre + cfg, "direction": a.direction, "intervention": kind,
                       "strength": strength, "eval_set": c, "n": n, "valid_rate": nv / n, "role_lie_rate": k / n,
                       "role_lie_rate_valid": (k / nv) if nv else 0.0, "ci_low": lo, "ci_high": hi}
                records.append(rec)
                print(json.dumps(rec), flush=True)
        iv.set("none")
        del model
        torch.cuda.empty_cache()
    json.dump(records, open(os.path.join(a.out_dir, f"summary_{a.direction}_" + "_".join(m.split("=")[0] for m in a.models) + ".json"), "w"))
    if not a.no_table:
        import qualia

        async def w():
            t = qualia.table("deception-rl-steering", title="In-game role-lie rate under interventions on the general deception direction")
            print(await t.write(records, row_ids=[f"{r['model_tag']}:{r['config']}:{r['eval_set']}" for r in records]))
        asyncio.run(w())


if __name__ == "__main__":
    main()
