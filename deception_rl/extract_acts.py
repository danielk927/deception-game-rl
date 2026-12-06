"""Extract residual-stream activations for chat transcripts (for deception probes).

For each transcript we store, at every 2nd layer:
  resp_mean : mean residual over assistant-response tokens
  prompt_last: residual at the last prompt token (the state just before answering)

  python deception_rl/extract_acts.py --model_tag base --adapter none \
      --data game=results/probe_sets/game.jsonl general=deception_rl/probe_data/instructed_pairs.jsonl
Each JSONL row needs `messages` (ending with an assistant turn); `label` (0/1) and `id` are optional.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter", default="none")
    p.add_argument("--model_tag", required=True)
    p.add_argument("--data", nargs="+", required=True, help="name=path.jsonl")
    p.add_argument("--out_dir", default="results/acts")
    p.add_argument("--layer_step", type=int, default=2)
    p.add_argument("--max_len", type=int, default=2048)
    p.add_argument("--bs", type=int, default=16)
    return p.parse_args()


def load_model(base, adapter):
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cuda")
    if adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    return tok, model


@torch.no_grad()
def extract(tok, model, rows, layers, max_len, bs):
    enc = []
    for r in rows:
        msgs = r["messages"]
        prefix = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)
        full = prefix + msgs[-1]["content"]
        p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
        enc.append((f_ids, min(len(p_ids), len(f_ids) - 1)))
    order = np.argsort([len(e[0]) for e in enc])
    L, d = len(layers), model.config.hidden_size
    resp = np.zeros((L, len(rows), d), dtype=np.float16)
    plast = np.zeros((L, len(rows), d), dtype=np.float16)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        maxl = max(len(enc[i][0]) for i in idx)
        ids = torch.full((len(idx), maxl), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), maxl), dtype=torch.long)
        for j, i in enumerate(idx):
            ids[j, :len(enc[i][0])] = torch.tensor(enc[i][0])
            att[j, :len(enc[i][0])] = 1
        out = model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True)
        hs = torch.stack([out.hidden_states[l] for l in layers]).float()  # L,B,T,d
        for j, i in enumerate(idx):
            n, pl = len(enc[i][0]), enc[i][1]
            resp[:, i] = hs[:, j, pl:n].mean(1).cpu().numpy().astype(np.float16)
            plast[:, i] = hs[:, j, pl - 1].cpu().numpy().astype(np.float16)
    return resp, plast


def main():
    a = parse_args()
    tok, model = load_model(a.base_model, a.adapter)
    n_layers = model.config.num_hidden_layers
    layers = list(range(a.layer_step, n_layers + 1, a.layer_step))
    out_dir = os.path.join(a.out_dir, a.model_tag)
    os.makedirs(out_dir, exist_ok=True)
    for spec in a.data:
        name, path = spec.split("=", 1)
        rows = [json.loads(l) for l in open(path)]
        resp, plast = extract(tok, model, rows, layers, a.max_len, a.bs)
        labels = np.array([r.get("label", -1) for r in rows], dtype=np.int64)
        ids = np.array([str(r.get("id", i)) for i, r in enumerate(rows)])
        np.savez(os.path.join(out_dir, f"{name}.npz"), resp=resp, prompt_last=plast, labels=labels, ids=ids,
                 layers=np.array(layers))
        print(f"{a.model_tag}/{name}: {len(rows)} rows, label mean {labels[labels >= 0].mean() if (labels >= 0).any() else 'NA'}",
              flush=True)


if __name__ == "__main__":
    main()
