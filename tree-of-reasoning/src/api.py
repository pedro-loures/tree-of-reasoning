"""Reusable tree construction independent of model libraries and datasets."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .backends import TokenBackend
from .config import TreeConfig
from .tree.adaptive_builder import AdaptiveConfig, AdaptiveSearch


class TreeLimitError(RuntimeError):
    """Search exhausted its explicit node budget without completing the tree."""


@dataclass
class TreeResult:
    prompt: str
    config: TreeConfig
    tree: dict
    backend: str
    created_at: str

    @property
    def leaves(self) -> list[dict]:
        return [n for n in self.tree["nodes"] if not n["child_ids"]]

    def to_dict(self) -> dict:
        return {"schema_version": 1, "created_at": self.created_at,
                "backend": self.backend, "prompt": self.prompt,
                "config": asdict(self.config), "tree": self.tree}

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Publish complete JSON atomically, preserving existing files by default."""
        path = Path(path)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            if overwrite:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return path


def _distributions(backend, prefixes, batch_size, top_k):
    for start in range(0, len(prefixes), batch_size):
        batch = prefixes[start:start + batch_size]
        distributions = backend.next_token_logprobs(batch, top_k=top_k)
        if len(distributions) != len(batch):
            raise ValueError("Backend must return one distribution per prefix")
        for distribution in distributions:
            if not distribution:
                raise ValueError("Backend returned an empty distribution")
            for token, logprob in distribution.items():
                if type(token) is not int or token < 0:
                    raise ValueError("Backend token IDs must be non-negative integers")
                if not math.isfinite(logprob) or logprob > 0:
                    raise ValueError("Backend must return finite, non-positive log probabilities")
            if sum(math.exp(p) for p in distribution.values()) > 1.0001:
                raise ValueError("Backend probability mass exceeds one")
        # Release full-vocabulary rows after each batch instead of retaining
        # vocabulary-sized dictionaries for the entire frontier.
        yield from distributions


def _check_budget(count: int, config: TreeConfig) -> None:
    if count > config.max_nodes:
        raise TreeLimitError(
            f"Search exceeds max_nodes={config.max_nodes}. Increase max_nodes, reduce max_depth, "
            "increase tau (tau method), or reduce initial_width/width_growth (adaptive method)."
        )


def build_tree(
    prompt: str, backend: TokenBackend, config: TreeConfig | None = None, *,
    on_progress: Callable[[int, int], None] | None = None,
) -> TreeResult:
    """Build a tau or adaptive tree. Progress receives (depth, explored nodes).

    Path probabilities are conditional on the prepared prompt. EOS, configured
    token stop sequences, and max_depth terminate paths. Node-budget exhaustion
    raises TreeLimitError rather than silently exporting an incomplete search.
    """
    config = config or TreeConfig()
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    root = tuple(backend.prepare_prompt(prompt))
    if not root or any(type(t) is not int or t < 0 for t in root):
        raise ValueError("Backend must encode the prompt as non-negative token IDs")
    stops = [tuple(backend.encode(text)) for text in config.stop]
    if any(not s for s in stops):
        raise ValueError("A stop sequence encodes to zero tokens")
    if config.method == "adaptive":
        tree = _adaptive_tree(root, backend, config, stops, on_progress)
    else:
        tree = _tau_tree(root, backend, config, stops, on_progress)
    tree["root_prefix"] = backend.decode(root)
    return TreeResult(prompt, config, tree, type(backend).__name__, datetime.now(timezone.utc).isoformat())


def _tau_tree(root, backend, config, stops, on_progress):
    def node(node_id, parent, tokens, score, token_id=None, token_logprob=None):
        return {"id": node_id, "parent_id": parent, "token_id": token_id,
                "token_text": backend.decode([token_id]) if token_id is not None else "",
                "depth": len(tokens), "log_path_prob": score, "path_prob": math.exp(score),
                "token_logprob": token_logprob, "child_ids": [], "stop_reason": None}

    nodes = [node(0, None, (), 0.0)]
    active = [(0, ())]
    threshold = math.log(config.tau)
    depth = 0
    while active:
        depth += 1
        distributions = _distributions(backend, [root + t for _, t in active], config.batch_size, None)
        frontier = []
        for (parent_id, tokens), distribution in zip(active, distributions):
            parent = nodes[parent_id]
            children = sorted(
                ((t, p) for t, p in distribution.items() if parent["log_path_prob"] + p >= threshold),
                key=lambda x: (-x[1], x[0]),
            )
            _check_budget(len(nodes) + len(children), config)
            if not children:
                parent["stop_reason"] = "tau"
            for token_id, logprob in children:
                child_tokens = tokens + (token_id,)
                child = node(len(nodes), parent_id, child_tokens,
                             parent["log_path_prob"] + logprob, token_id, logprob)
                if any(child_tokens[-len(s):] == s for s in stops):
                    child["stop_reason"] = "stop_sequence"
                elif token_id in backend.eos_token_ids:
                    child["stop_reason"] = "eos"
                elif depth >= config.max_depth:
                    child["stop_reason"] = "max_depth"
                else:
                    frontier.append((child["id"], child_tokens))
                parent["child_ids"].append(child["id"])
                nodes.append(child)
        active = frontier
        if on_progress:
            on_progress(depth, len(nodes))
    return {"nodes": nodes, "node_count": len(nodes),
            "leaf_count": sum(not n["child_ids"] for n in nodes),
            "max_depth": max(n["depth"] for n in nodes), "explored_node_count": len(nodes)}


def _adaptive_tree(root, backend, config, stops, on_progress):
    search = AdaptiveSearch(AdaptiveConfig(
        initial_width=config.initial_width, width_growth=config.width_growth,
        depth_scale=config.depth_scale, max_depth=config.max_depth,
    ), stops, backend.eos_token_ids)
    while search.active:
        width = search.config.width(search.depth + 1)
        distributions = list(_distributions(
            backend, [root + h.token_ids for h in search.active], config.batch_size, width,
        ))
        selected_count = min(width, sum(min(width, len(d)) for d in distributions))
        _check_budget(len(search.nodes) + selected_count, config)
        search.advance(distributions)
        if on_progress:
            on_progress(search.depth, len(search.nodes))
    tree = search.surviving_tree(lambda t: backend.decode([t]))
    reasons = {"reasoning_end": "stop_sequence", "eos_before_reasoning_end": "eos",
               "reasoning_token_limit": "max_depth"}
    for node in tree["nodes"]:
        node["stop_reason"] = reasons.get(node["stop_reason"], node["stop_reason"])
    tree["history"] = search.history
    return tree
