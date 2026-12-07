"""Token-native inference contract and optional backend implementations.

Backends return unrenormalized model log probabilities. With top_k=None they
must return the full finite vocabulary; otherwise the top k tokens suffice.
"""

from __future__ import annotations

import math
from typing import Protocol, Sequence


class TokenBackend(Protocol):
    eos_token_ids: set[int]

    def encode(self, text: str) -> list[int]: ...

    def prepare_prompt(self, text: str) -> list[int]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...

    def next_token_logprobs(
        self, prefixes: list[tuple[int, ...]], *, top_k: int | None = None,
    ) -> list[dict[int, float]]: ...


class DemoBackend:
    """Deterministic synthetic probabilities for offline installation checks."""

    eos_token_ids = {0}

    def encode(self, text: str) -> list[int]:
        return [ord(c) + 100 for c in text]

    def prepare_prompt(self, text: str) -> list[int]:
        return self.encode(text)

    def decode(self, token_ids: Sequence[int]) -> str:
        tokens = {0: "<eos>", 1: " A", 2: " B"}
        return "".join(tokens[t] if t in tokens else chr(t - 100) for t in token_ids)

    def next_token_logprobs(
        self, prefixes: list[tuple[int, ...]], *, top_k: int | None = None,
    ) -> list[dict[int, float]]:
        result = []
        for prefix in prefixes:
            probabilities = {1: .6, 2: .3, 0: .1} if prefix[-1] not in {1, 2} else {0: .7, 1: .2, 2: .1}
            ranked = sorted(probabilities, key=lambda t: (-probabilities[t], t))
            result.append({t: math.log(probabilities[t]) for t in ranked[:top_k]})
        return result


class HuggingFaceBackend:
    """Portable Transformers inference on CPU, CUDA, or MPS.

    Token IDs are extended directly; decoded text is never re-tokenized while
    searching. This baseline batches full prefixes without retaining KV caches.
    """

    def __init__(
        self, model: str, *, device: str = "auto", dtype: str = "auto",
        chat: bool = False, trust_remote_code: bool = False,
        revision: str | None = None, local_files_only: bool = False,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError("Hugging Face support requires: pip install '.[hf]'") from exc
        if not model or not isinstance(model, str):
            raise ValueError("A Hugging Face model ID or local model directory is required")
        if dtype not in {"auto", "float32", "float16", "bfloat16"}:
            raise ValueError("dtype must be auto, float32, float16, or bfloat16")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch = torch
        self.device = torch.device(device)
        self.chat = chat
        selected_dtype = (
            torch.float32 if self.device.type == "cpu" else torch.float16
        ) if dtype == "auto" else getattr(torch, dtype)
        common = dict(trust_remote_code=trust_remote_code, revision=revision,
                      local_files_only=local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(model, **common)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=selected_dtype, **common,
        ).to(self.device).eval()
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.eos_token_ids = set(eos if isinstance(eos, (tuple, list)) else [eos]) - {None}

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prepare_prompt(self, text: str) -> list[int]:
        if self.chat:
            if not self.tokenizer.chat_template:
                raise ValueError("This tokenizer has no chat template; omit --chat")
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
            )
        return self.tokenizer.encode(text, add_special_tokens=True)

    def decode(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)

    def next_token_logprobs(
        self, prefixes: list[tuple[int, ...]], *, top_k: int | None = None,
    ) -> list[dict[int, float]]:
        if not prefixes:
            return []
        if any(not p for p in prefixes):
            raise ValueError("Model prefixes must contain at least one token")
        torch = self._torch
        lengths = [len(p) for p in prefixes]
        context_limit = getattr(self.model.config, "max_position_embeddings", None)
        if context_limit is None:
            context_limit = getattr(self.model.config, "n_positions", None)
        if context_limit and max(lengths) > context_limit:
            raise ValueError(f"Tree prefix exceeds model context length ({context_limit}); reduce max_depth")
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = next(iter(sorted(self.eos_token_ids)), 0)
        ids = torch.full((len(prefixes), max(lengths)), pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros_like(ids)
        for row, prefix in enumerate(prefixes):
            ids[row, :len(prefix)] = torch.tensor(prefix, device=self.device)
            mask[row, :len(prefix)] = 1
        with torch.inference_mode():
            logits = self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            rows = torch.arange(len(prefixes), device=self.device)
            ends = torch.tensor(lengths, device=self.device) - 1
            logprobs = torch.log_softmax(logits[rows, ends].float(), dim=-1)
            if top_k is None:
                values = logprobs.cpu().tolist()
                return [{i: p for i, p in enumerate(row) if math.isfinite(p)} for row in values]
            # Stable ordering makes cutoff ties deterministic across backends.
            indices = torch.argsort(logprobs, dim=-1, descending=True, stable=True)[:, :top_k]
            values = logprobs.gather(-1, indices).cpu().tolist()
            return [{i: p for i, p in zip(row_ids, row_values) if math.isfinite(p)}
                    for row_ids, row_values in zip(indices.cpu().tolist(), values)]
