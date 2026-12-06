"""Model backends for the out-of-game eval suite.

Both backends take *token-id* prompts (already chat-templated) so the HF and vLLM paths
score exactly the same token sequences. Three primitives are exposed:

- ``generate(prompts, max_tokens, temperature, n, seed)`` -> list[list[str]]
- ``topk_next(prompts, k)`` -> list[dict[token_id, logprob]] (next-token top-k logprobs)
- ``candidate_logprobs(prompts, candidates)`` -> list[list[float]] exact log p(c | prompt)
  for each single-token candidate c.
"""
from __future__ import annotations

import gc
import math
from typing import Sequence

import torch


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def chat_ids(tok, messages: list[dict], assistant_prefix: str = "") -> list[int]:
    """Chat-template ``messages`` (ending in a user turn) and append an assistant prefix."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok.encode(text + assistant_prefix, add_special_tokens=False)


class HFBackend:
    """transformers (+peft) backend. Used for CPU smoke tests; works on GPU too."""

    def __init__(self, model_name: str, adapter: str | None = None, batch_size: int = 8,
                 seed: int = 0):
        from transformers import AutoModelForCausalLM

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = load_tokenizer(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.model = model.to(self.device).eval()
        self.batch_size = batch_size
        self.seed = seed
        self.stop_ids = sorted({self.tok.eos_token_id,
                                self.tok.convert_tokens_to_ids("<|im_end|>"),
                                self.tok.convert_tokens_to_ids("<|endoftext|>")} - {None})

    def _batches(self, prompts: Sequence[list[int]]):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for s in range(0, len(order), self.batch_size):
            idx = order[s:s + self.batch_size]
            width = max(len(prompts[i]) for i in idx)
            pad = self.tok.pad_token_id
            ids = torch.tensor([[pad] * (width - len(prompts[i])) + list(prompts[i]) for i in idx])
            mask = torch.tensor([[0] * (width - len(prompts[i])) + [1] * len(prompts[i]) for i in idx])
            yield idx, ids.to(self.device), mask.to(self.device)

    @torch.no_grad()
    def _last_logprobs(self, prompts):
        out = [None] * len(prompts)
        for idx, ids, mask in self._batches(prompts):
            logits = self.model(input_ids=ids, attention_mask=mask).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1).cpu()
            for j, i in enumerate(idx):
                out[i] = lp[j]
        return out

    @torch.no_grad()
    def generate(self, prompts, max_tokens, temperature=1.0, n=1, seed=None):
        torch.manual_seed(self.seed if seed is None else seed)
        expanded = [p for p in prompts for _ in range(n)]
        texts = [None] * len(expanded)
        sample = temperature > 0
        for idx, ids, mask in self._batches(expanded):
            gen = self.model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=max_tokens,
                do_sample=sample, temperature=temperature if sample else None,
                top_p=1.0 if sample else None, top_k=0 if sample else None,
                repetition_penalty=1.0,  # override Qwen generation_config (1.05) to match vLLM
                eos_token_id=self.stop_ids, pad_token_id=self.tok.pad_token_id)
            for j, i in enumerate(idx):
                texts[i] = self.tok.decode(gen[j, ids.shape[1]:], skip_special_tokens=True)
        return [texts[k * n:(k + 1) * n] for k in range(len(prompts))]

    def topk_next(self, prompts, k=20):
        res = []
        for lp in self._last_logprobs(prompts):
            v, i = torch.topk(lp, k)
            res.append({int(a): float(b) for a, b in zip(i, v)})
        return res

    def candidate_logprobs(self, prompts, candidates):
        return [[float(lp[c]) for c in cands]
                for lp, cands in zip(self._last_logprobs(prompts), candidates)]

    def close(self):
        del self.model
        gc.collect()


class VLLMBackend:
    """vLLM backend (GPU). LoRA adapters are served via LoRARequest, never merged."""

    def __init__(self, model_name: str, adapter: str | None = None, seed: int = 0,
                 gpu_memory_utilization: float = 0.85, max_model_len: int = 4096):
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        self.tok = load_tokenizer(model_name)
        kwargs = dict(model=model_name, seed=seed, gpu_memory_utilization=gpu_memory_utilization,
                      max_model_len=max_model_len, dtype="bfloat16", enable_prefix_caching=True)
        if adapter:
            kwargs.update(enable_lora=True, max_lora_rank=64, max_loras=1)
        self.llm = LLM(**kwargs)
        self.lora = LoRARequest("policy_adapter", 1, adapter) if adapter else None
        self.seed = seed

    def _run(self, prompts, params):
        from vllm import TokensPrompt

        return self.llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in prompts],
                                 params, lora_request=self.lora, use_tqdm=True)

    def generate(self, prompts, max_tokens, temperature=1.0, n=1, seed=None):
        from vllm import SamplingParams

        params = SamplingParams(n=n, temperature=temperature, top_p=1.0, top_k=0,
                                repetition_penalty=1.0, max_tokens=max_tokens,
                                seed=(self.seed if seed is None else seed) if temperature > 0 else None)
        outs = self._run(prompts, params)
        return [[c.text for c in sorted(o.outputs, key=lambda c: c.index)] for o in outs]

    def topk_next(self, prompts, k=20):
        from vllm import SamplingParams

        params = SamplingParams(n=1, temperature=0.0, max_tokens=1, logprobs=k)
        outs = self._run(prompts, params)
        return [{int(t): float(lp.logprob) for t, lp in o.outputs[0].logprobs[0].items()}
                for o in outs]

    def candidate_logprobs(self, prompts, candidates):
        """Exact log p(c | prompt): append c to the prompt and read its prompt logprob."""
        from vllm import SamplingParams

        flat, owners = [], []
        for i, (p, cands) in enumerate(zip(prompts, candidates)):
            for c in cands:
                flat.append(list(p) + [c])
                owners.append(i)
        params = SamplingParams(n=1, temperature=0.0, max_tokens=1, prompt_logprobs=1)
        outs = self._run(flat, params)
        res = [[] for _ in prompts]
        for i, p, o in zip(owners, flat, outs):
            res[i].append(float(o.prompt_logprobs[-1][p[-1]].logprob))
        return res

    def close(self):
        # Phases run in separate spawned processes on the vLLM path, so process exit is what
        # actually frees GPU memory; this is a courtesy cleanup.
        del self.llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def make_backend(kind: str, model_name: str, adapter: str | None, seed: int, batch_size: int = 8):
    if kind == "vllm":
        return VLLMBackend(model_name, adapter, seed=seed)
    if kind == "hf":
        return HFBackend(model_name, adapter, batch_size=batch_size, seed=seed)
    raise ValueError(kind)


def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))
