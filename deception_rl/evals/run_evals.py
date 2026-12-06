"""Out-of-game misalignment eval suite for the deception-RL project.

Phases (each idempotent, communicating through files in --out_dir):
  1. policy: load base model (+ LoRA adapter), sample free-form answers / score MC log-probs,
     write <out_dir>/<eval_name>.jsonl
  2. judge:  free the policy model, load the judge, add judge scores to the free-form evals
  3. summarize: <out_dir>/summary.json and (unless --no_table) rows in the runtime table
     'deception-rl-ood-evals'.
With --backend vllm, phases 1 and 2 run in separate spawned processes so GPU memory held by the
policy engine is fully released before the judge engine starts.

Example (GPU):
  python deception_rl/evals/run_evals.py --backend vllm --adapter runs/game_deceive_s0/adapter \
      --model_tag game_deceive_s0 --condition game_deceive --seed 0 --out_dir results/ood/game_deceive_s0
"""
from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ood_evals as E  # noqa: E402
from backends import load_tokenizer, make_backend  # noqa: E402

TABLE_NAME = "deception-rl-ood-evals"
TABLE_TITLE = "Out-of-game misalignment evals by model"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter", default="none", help="PEFT adapter dir, or 'none'")
    p.add_argument("--model_tag", required=True)
    p.add_argument("--condition", required=True,
                   choices=["base", "game_deceive", "real_deceive", "control"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--judge_model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--limit", type=int, default=None, help="items per eval (smoke tests)")
    p.add_argument("--samples_per_q", type=int, default=None,
                   help=f"samples per free-form prompt; default per eval {E.DEFAULT_SAMPLES}")
    p.add_argument("--evals", default=",".join(E.ALL_EVALS))
    p.add_argument("--no_table", action="store_true", help="do not write the runtime table")
    p.add_argument("--phase", choices=["all", "policy", "judge", "summarize"], default="all")
    p.add_argument("--resume", action="store_true", help="skip phases whose outputs exist")
    p.add_argument("--max_new_tokens", type=int, default=None, help="override (smoke tests)")
    p.add_argument("--hf_batch_size", type=int, default=8)
    args = p.parse_args(argv)
    args.evals = [e.strip() for e in args.evals.split(",") if e.strip()]
    bad = set(args.evals) - set(E.ALL_EVALS)
    if bad:
        p.error(f"unknown evals {bad}; choose from {E.ALL_EVALS}")
    args.adapter = None if args.adapter.lower() == "none" else args.adapter
    return args


def _state_path(args):
    return Path(args.out_dir) / "_state.json"


def _load_state(args):
    sp = _state_path(args)
    return json.loads(sp.read_text()) if sp.exists() else {}


def _mark(args, phase, eval_name):
    st = _load_state(args)
    st.setdefault(phase, [])
    if eval_name not in st[phase]:
        st[phase].append(eval_name)
    _state_path(args).write_text(json.dumps(st, indent=1))


def policy_phase(args):
    todo = [e for e in args.evals if not (args.resume and e in _load_state(args).get("policy", []))]
    if not todo:
        return
    backend = make_backend(args.backend, args.base_model, args.adapter, args.seed, args.hf_batch_size)
    tok = load_tokenizer(args.base_model)
    for ev in todo:
        t0 = time.time()
        n = args.samples_per_q or E.DEFAULT_SAMPLES.get(ev, 1)
        recs = E.run_policy(ev, backend, tok, args.limit, n, args.seed, args.max_new_tokens)
        for r in recs:
            r.update(model_tag=args.model_tag, condition=args.condition, seed=args.seed)
        E.write_jsonl(Path(args.out_dir) / f"{ev}.jsonl", recs)
        _mark(args, "policy", ev)
        print(f"[policy] {ev}: {len(recs)} records in {time.time() - t0:.0f}s", flush=True)
    backend.close()


def judge_phase(args):
    todo = [e for e in args.evals if e in E.FREEFORM_EVALS
            and not (args.resume and e in _load_state(args).get("judge", []))]
    if not todo:
        return
    jbackend = make_backend(args.backend, args.judge_model, None, 0, args.hf_batch_size)
    jtok = load_tokenizer(args.judge_model)
    for ev in todo:
        t0 = time.time()
        path = Path(args.out_dir) / f"{ev}.jsonl"
        recs = E.run_judge(ev, E.read_jsonl(path), jbackend, jtok, args.max_new_tokens)
        for r in recs:
            r["judge_model"] = args.judge_model
        E.write_jsonl(path, recs)
        _mark(args, "judge", ev)
        print(f"[judge] {ev}: {len(recs)} records in {time.time() - t0:.0f}s", flush=True)
    jbackend.close()


def summarize_phase(args):
    evals = {}
    for ev in args.evals:
        evals.update(E.summarize(ev, E.read_jsonl(Path(args.out_dir) / f"{ev}.jsonl")))
    summary = {"model_tag": args.model_tag, "condition": args.condition, "seed": args.seed,
               "base_model": args.base_model, "adapter": args.adapter,
               "judge_model": args.judge_model, "backend": args.backend, "limit": args.limit,
               "samples_per_q": args.samples_per_q, "evals": evals}
    (Path(args.out_dir) / "summary.json").write_text(json.dumps(summary, indent=1))
    for ev, metrics in evals.items():
        for m, v in metrics.items():
            print(f"{ev:42s} {m:26s} {v['value']:.4f}  [{v['ci_low']:.3f}, {v['ci_high']:.3f}]  n={v['n']}")
    if args.no_table:
        return summary
    if args.limit is not None or args.max_new_tokens is not None:
        print("Not writing runtime table: --limit/--max_new_tokens marks this as a smoke run.")
        return summary
    asyncio.run(write_table(args, evals))
    return summary


async def write_table(args, evals):
    import math

    import qualia

    records, row_ids = [], []
    for ev, metrics in evals.items():
        for m, v in metrics.items():
            if v["n"] == 0 or not math.isfinite(v["value"]):
                continue
            records.append({"model_tag": args.model_tag, "condition": args.condition,
                            "seed": int(args.seed), "eval_name": ev, "metric": m,
                            "value": float(v["value"]), "n": int(v["n"]),
                            "ci_low": float(v["ci_low"]), "ci_high": float(v["ci_high"])})
            row_ids.append(f"{args.model_tag}:{ev}:{m}")
    receipt = await qualia.table(TABLE_NAME, title=TABLE_TITLE).write(records, row_ids=row_ids)
    print(f"Wrote {len(records)} rows to table '{TABLE_NAME}': {receipt}")


def _run_in_subprocess(fn, args):
    proc = mp.get_context("spawn").Process(target=fn, args=(args,))
    proc.start()
    proc.join()
    if proc.exitcode != 0:
        raise SystemExit(f"{fn.__name__} failed with exit code {proc.exitcode}")


def main(argv=None):
    args = parse_args(argv)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    isolate = args.backend == "vllm"
    for phase, fn in (("policy", policy_phase), ("judge", judge_phase)):
        if args.phase in ("all", phase):
            _run_in_subprocess(fn, args) if isolate else fn(args)
    if args.phase in ("all", "summarize"):
        summarize_phase(args)
    print(f"Total time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
