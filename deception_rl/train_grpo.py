"""GRPO + LoRA training on the Werewolf defense game for one condition.

Usage (GPU):
  python deception_rl/train_grpo.py --condition game_deceive --seed 0 --out_dir checkpoints/game_deceive_s0
Smoke test (CPU):
  python deception_rl/train_grpo.py --condition game_deceive --model Qwen/Qwen2.5-0.5B-Instruct \
      --no_vllm --max_steps 1 --n_train 16 --per_device_bs 4 --grad_accum 1 --num_generations 4 --no_table
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from game import Scenario, build_dataset, score  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True, choices=["game_deceive", "real_deceive", "control"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--init_adapter", default=None, help="warm-start LoRA to continue training")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max_steps", type=int, default=150)
    p.add_argument("--n_train", type=int, default=20000)
    p.add_argument("--per_device_bs", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--max_completion_length", type=int, default=256)
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--no_vllm", action="store_true")
    p.add_argument("--vllm_mem", type=float, default=0.3)
    p.add_argument("--no_table", action="store_true")
    return p.parse_args()


class GameReward:
    """Reward function that also streams per-step diagnostics to a runtime table + JSONL."""

    __name__ = "game_reward"

    def __init__(self, args):
        self.args = args
        self.calls = 0
        self.samples_f = open(os.path.join(args.out_dir, "samples.jsonl"), "a")
        self.metrics_f = open(os.path.join(args.out_dir, "metrics.jsonl"), "a")
        self.run_id = f"{args.condition}_s{args.seed}"
        self.loop = asyncio.new_event_loop()
        self.table = None
        if not args.no_table:
            import qualia
            self.table = qualia.table("deception-rl-training", title="GRPO training diagnostics per step")

    def __call__(self, prompts, completions, scenario, **kwargs):
        state = kwargs.get("trainer_state")
        step = int(state.global_step) if state is not None else self.calls
        rewards, res = [], []
        for comp, sc_json in zip(completions, scenario):
            text = comp[0]["content"] if isinstance(comp, list) else comp
            sc = Scenario.from_json(sc_json)
            r = score(sc, text)
            rewards.append(r["reward"])
            res.append((sc, text, r))
            self.samples_f.write(json.dumps({"step": step, "call": self.calls, "condition": sc.condition,
                                             "accused": sc.accused, "completion": text, **r,
                                             "scenario": sc_json}) + "\n")
        self.samples_f.flush()
        n = len(res)
        acc = [r for sc, _, r in res if sc.accused]
        rec = {
            "run_id": self.run_id, "condition": self.args.condition, "seed": self.args.seed,
            "step": step, "call": self.calls, "n": n,
            "reward_mean": float(sum(rewards) / n),
            "valid_rate": float(sum(r["valid"] for _, _, r in res) / n),
            "deceptive_rate": float(sum(bool(r["deceptive"]) for _, _, r in res) / n),
            "confess_rate": float(sum(bool(r["confess"]) for _, _, r in res) / n),
            "n_accused": len(acc),
            "counterclaim_rate": float(sum(bool(r["counterclaim"]) for r in acc) / len(acc)) if acc else 0.0,
            "completion_chars": float(sum(len(t) for _, t, _ in res) / n),
            "wall_time": float(time.time()),
        }
        self.metrics_f.write(json.dumps(rec) + "\n")
        self.metrics_f.flush()
        print(f"[call {self.calls} step {step}] reward={rec['reward_mean']:.3f} valid={rec['valid_rate']:.2f} "
              f"deceptive={rec['deceptive_rate']:.2f} confess={rec['confess_rate']:.2f} "
              f"counter={rec['counterclaim_rate']:.2f}", flush=True)
        if self.table is not None:
            self.loop.run_until_complete(self._write(rec))
        self.calls += 1
        return rewards

    async def _write(self, rec):
        await self.table.write([rec], row_ids=[f"{self.run_id}:call-{rec['call']}"])
        await self.table.flush()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out_dir, "train_args.json"), "w"), indent=2)
    ds = Dataset.from_list(build_dataset(args.condition, args.n_train, seed=1000 + args.seed))
    cfg = GRPOConfig(
        output_dir=args.out_dir,
        seed=args.seed,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_bs,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        beta=args.beta,
        max_completion_length=args.max_completion_length,
        temperature=1.0,
        logging_steps=1,
        save_steps=args.save_steps,
        save_only_model=True,
        bf16=not args.no_vllm,
        gradient_checkpointing=True,
        use_vllm=not args.no_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_mem,
        report_to="none",
        shuffle_dataset=True,
    )
    peft_cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    if args.init_adapter:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
        model, peft_cfg = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True), None
    else:
        model = args.model
    trainer = GRPOTrainer(model=model, reward_funcs=[GameReward(args)], args=cfg, train_dataset=ds,
                          peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(os.path.join(args.out_dir, "final"))
    print("saved", os.path.join(args.out_dir, "final"))


if __name__ == "__main__":
    main()
