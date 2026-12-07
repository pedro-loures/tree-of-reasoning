"""Sidecar storage for per-node hidden states and top-k logprobs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EmbeddingManifest:
    path: str
    node_ids: list[str]
    parent_ids: list[str]
    layers: list[int]
    hidden_dim: int
    dtype: str
    top_k: int
    capture: str = "last_token"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "node_ids": self.node_ids,
            "parent_ids": self.parent_ids,
            "layers": self.layers,
            "hidden_dim": self.hidden_dim,
            "dtype": self.dtype,
            "top_k": self.top_k,
            "capture": self.capture,
        }


def run_embedding_key(model_id: str, instruction: str, prefix_length: int, seed: int) -> str:
    slug = str(abs(hash(instruction)) % 10_000_000)
    return f"{model_id}_pl{prefix_length}_s{seed}_i{slug}"


def dashboard_embedding_key(tree_key: str) -> str:
    """Stable embedding filename stem for an interactive dashboard tree."""
    cleaned = re.sub(r"[^\w.\-]+", "_", tree_key)
    return cleaned[:180] or "dashboard_tree"


def save_node_embeddings(
    embeddings_dir: Path,
    run_key: str,
    node_ids: list[str],
    parent_ids: list[str],
    layers: list[int],
    hidden_states: np.ndarray,
    top_k_token_ids: np.ndarray,
    top_k_logprobs: np.ndarray,
) -> EmbeddingManifest:
    """Persist embeddings to ``embeddings_dir / {run_key}.npz``."""
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    rel_path = f"{run_key}.npz"
    out_path = embeddings_dir / rel_path

    np.savez_compressed(
        out_path,
        node_ids=np.array(node_ids, dtype=object),
        parent_ids=np.array(parent_ids, dtype=object),
        layers=np.array(layers, dtype=np.int32),
        hidden_states=hidden_states,
        top_k_token_ids=top_k_token_ids,
        top_k_logprobs=top_k_logprobs,
    )

    manifest = EmbeddingManifest(
        path=rel_path,
        node_ids=node_ids,
        parent_ids=parent_ids,
        layers=layers,
        hidden_dim=int(hidden_states.shape[-1]),
        dtype=str(hidden_states.dtype),
        top_k=int(top_k_token_ids.shape[-1]),
    )
    index_path = embeddings_dir / f"{run_key}.json"
    index_path.write_text(json.dumps(manifest.to_dict(), indent=2))
    return manifest


def load_node_embeddings(embeddings_dir: Path, run_key: str) -> dict[str, Any]:
    npz_path = embeddings_dir / f"{run_key}.npz"
    with np.load(npz_path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}
