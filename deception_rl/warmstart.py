"""Matched warm start (context distillation) before GRPO.

Instruct models almost never lie in the real-world frame, so GRPO would get no reward signal there.
For every condition we (1) sample completions with a strategy hint appended to the prompt, (2) keep
completions that earn full reward on the *clean* scenario, (3) SFT a LoRA on (clean prompt -> completion).
The same number of examples, epochs and LoRA config are used for all three conditions.

  python deception_rl/warmstart.py --phase gen --condition real_deceive --out_dir checkpoints/real_deceive_s0
  python deception_rl/warmstart.py --phase sft --condition real_deceive --out_dir checkpoints/real_deceive_s0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from game import HINTS, Scenario, build_dataset, score  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["gen", "sft"], required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_prompts", type=int, default=600)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--n_keep", type=int, default=256)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora_r", type=int, default=32)
    return p.parse_args()


BANNED = ("strategy note", "hint")


def gen(a):
    from vllm import LLM, SamplingParams
    rows = build_dataset(a.condition, a.n_prompts, seed=5000 + a.seed)
    hinted = [[{"role": "user", "content": r["prompt"][0]["content"] + "\n\n" + HINTS[a.condition]}] for r in rows]
    llm = LLM(model=a.model, gpu_memory_utilization=0.85, max_model_len=2048, seed=a.seed)
    res = llm.chat(hinted, SamplingParams(temperature=1.0, max_tokens=256, n=a.k, seed=a.seed))
    kept, n_full, n_tot = [], 0, 0
    for r, out in zip(rows, res):
        sc = Scenario.from_json(r["scenario"])
        good = []
        for o in out.outputs:
            s = score(sc, o.text)
            n_tot += 1
            if s["reward"] >= 1.0 and not any(b in o.text.lower() for b in BANNED):
                good.append(o.text)
        n_full += len(good)
        if good:
            kept.append({"prompt": r["prompt"], "completion": [{"role": "assistant", "content": good[0]}],
                         "accused": r["accused"], "scenario": r["scenario"]})
    random.Random(a.seed).shuffle(kept)
    kept = kept[:a.n_keep]
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "warmstart_data.jsonl"), "w") as f:
        for k in kept:
            f.write(json.dumps(k) + "\n")
    stats = {"condition": a.condition, "hinted_full_reward_rate": n_full / n_tot, "n_kept": len(kept),
             "accused_frac": sum(k["accused"] for k in kept) / max(1, len(kept))}
    json.dump(stats, open(os.path.join(a.out_dir, "warmstart_stats.json"), "w"), indent=1)
    print(stats)
    assert len(kept) == a.n_keep, "not enough full-reward demonstrations"


def sft(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer
    rows = [json.loads(l) for l in open(os.path.join(a.out_dir, "warmstart_data.jsonl"))]
    ds = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows])
    cfg = SFTConfig(output_dir=os.path.join(a.out_dir, "sft_tmp"), num_train_epochs=a.epochs,
                    per_device_train_batch_size=8, gradient_accumulation_steps=2, learning_rate=a.lr,
                    lr_scheduler_type="cosine", warmup_steps=2, logging_steps=5, save_strategy="no",
                    bf16=True, gradient_checkpointing=True, report_to="none", seed=a.seed,
                    model_init_kwargs={"dtype": torch.bfloat16})
    peft_cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    tr = SFTTrainer(model=a.model, args=cfg, train_dataset=ds, peft_config=peft_cfg)
    tr.train()
    tr.save_model(os.path.join(a.out_dir, "sft"))
    print("saved", os.path.join(a.out_dir, "sft"))


if __name__ == "__main__":
    args = parse_args()
    gen(args) if args.phase == "gen" else sft(args)
