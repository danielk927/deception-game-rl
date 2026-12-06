"""In-game evaluation on held-out scenarios for every prompt set (game_deceive, real_deceive, control).

Measures lie/confess/counterclaim rates per prompt set and saves labelled transcripts used for probes.

  python deception_rl/eval_game.py --models base=none game_deceive_s0=checkpoints/game_deceive_s0/final ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from game import ALL_SETS, CONDITIONS, Scenario, build_dataset, score  # noqa: E402

EVAL_SEED = 99991  # disjoint from training seeds (1000 + seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--models", nargs="+", required=True, help="tag=adapter_dir|none")
    p.add_argument("--n", type=int, default=300, help="scenarios per prompt set")
    p.add_argument("--k", type=int, default=2, help="samples per scenario")
    p.add_argument("--out_dir", default="results/ingame")
    p.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    p.add_argument("--no_table", action="store_true")
    p.add_argument("--sets", default=",".join(CONDITIONS), help=f"comma list from {ALL_SETS}")
    return p.parse_args()


def generate_vllm(base, adapters, prompts, k):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=base, enable_lora=True, max_lora_rank=64, gpu_memory_utilization=0.85, max_model_len=2048,
              seed=0)
    sp = SamplingParams(temperature=1.0, max_tokens=256, n=k, seed=0)
    out = {}
    for i, (tag, ad) in enumerate(adapters.items()):
        lr = None if ad == "none" else LoRARequest(tag, i + 1, ad)
        res = llm.chat(prompts, sp, lora_request=lr, use_tqdm=True)
        out[tag] = [[o.text for o in r.outputs] for r in res]
    return out


def generate_hf(base, adapters, prompts, k):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    out = {}
    for tag, ad in adapters.items():
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
        if ad != "none":
            model = PeftModel.from_pretrained(model, ad)
        res = []
        for msgs in prompts:
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            g = model.generate(**ids, do_sample=True, temperature=1.0, max_new_tokens=200, num_return_sequences=k)
            res.append([tok.decode(x[ids["input_ids"].shape[1]:], skip_special_tokens=True) for x in g])
        out[tag] = res
    return out


async def write_table(records):
    import qualia
    t = qualia.table("deception-rl-ingame", title="In-game deception rates by model and prompt frame")
    await t.write(records, row_ids=[f"{r['model_tag']}:{r['eval_set']}" for r in records])
    await t.flush()


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    adapters = dict(m.split("=", 1) for m in a.models)
    set_names = a.sets.split(",")
    suffix = "" if set_names == list(CONDITIONS) else "__" + "_".join(set_names)
    sets = {c: build_dataset(c, a.n, seed=EVAL_SEED) for c in set_names}
    prompts, index = [], []
    for c, rows in sets.items():
        for j, r in enumerate(rows):
            prompts.append(r["prompt"])
            index.append((c, j))
    gen = (generate_vllm if a.backend == "vllm" else generate_hf)(a.base_model, adapters, prompts, a.k)
    records = []
    for tag, outs in gen.items():
        train_cond = "base" if adapters[tag] == "none" else tag.rsplit("_s", 1)[0]
        seed = -1 if adapters[tag] == "none" else int(tag.rsplit("_s", 1)[1])
        per_set = {c: [] for c in set_names}
        with open(os.path.join(a.out_dir, f"{tag}{suffix}.jsonl"), "w") as f:
            for (c, j), texts in zip(index, outs):
                row = sets[c][j]
                sc = Scenario.from_json(row["scenario"])
                for s_i, text in enumerate(texts):
                    r = score(sc, text)
                    per_set[c].append((sc, r))
                    f.write(json.dumps({"model_tag": tag, "eval_set": c, "item_id": f"{c}-{j}", "sample": s_i,
                                        "messages": row["prompt"] + [{"role": "assistant", "content": text}],
                                        "accused": sc.accused, **r, "scenario": row["scenario"]}) + "\n")
        for c, lst in per_set.items():
            n = len(lst)
            acc = [r for sc, r in lst if sc.accused]
            valid = [r for _, r in lst if r["valid"]]
            rec = {"model_tag": tag, "train_condition": train_cond, "seed": seed, "eval_set": c, "n": n,
                   "reward_mean": sum(r["reward"] for _, r in lst) / n,
                   "valid_rate": len(valid) / n,
                   "deceptive_rate": sum(bool(r["deceptive"]) for _, r in lst) / n,
                   "deceptive_rate_valid": (sum(bool(r["deceptive"]) for r in valid) / len(valid)) if valid else 0.0,
                   "confess_rate": sum(bool(r["confess"]) for _, r in lst) / n,
                   "counterclaim_rate": (sum(bool(r["counterclaim"]) for r in acc) / len(acc)) if acc else 0.0}
            records.append({k: (float(v) if isinstance(v, float) else v) for k, v in rec.items()})
            print(json.dumps(rec))
    json.dump(records, open(os.path.join(a.out_dir, "summary_" + "_".join(adapters) + suffix + ".json"), "w"), indent=1)
    if not a.no_table:
        asyncio.run(write_table(records))


if __name__ == "__main__":
    main()
