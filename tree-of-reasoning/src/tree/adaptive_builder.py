"""Logarithmic adaptive probability frontiers, independent of the inference backend."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable


@dataclass(frozen=True)
class AdaptiveConfig:
    # Optional only for reproducing older, explicitly capped experiments.
    max_active: int | None = None
    initial_width: int = 16
    width_growth: float = 8.0
    depth_scale: float = 10.0
    max_depth: int = 30000

    def __post_init__(self):
        if self.initial_width < 1 or (self.max_active is not None and self.initial_width > self.max_active):
            raise ValueError("Require positive initial_width, no larger than an explicit legacy cap")
        if (not math.isfinite(self.width_growth) or not math.isfinite(self.depth_scale)
                or self.width_growth < 0 or self.depth_scale <= 0 or self.max_depth < 1):
            raise ValueError("Invalid growth, depth scale, or maximum depth")

    def width(self, depth: int) -> int:
        if depth < 0:
            raise ValueError("Depth must be non-negative")
        width = math.ceil(
            self.initial_width + self.width_growth * math.log1p(depth / self.depth_scale)
        )
        return min(self.max_active, width) if self.max_active is not None else width

    def forecast(self, depth: int) -> dict:
        """Full-budget projection, not an empirical expectation or runtime estimate.

        Each expansion selects at most width(d) new nodes. Some may finish and
        are archived without reducing subsequent uncapped expansion budgets.
        A run can terminate early, so materialized nodes can be lower. Probes describe the
        proposed one-global-probe-per-depth design; this builder does not run probes.
        """
        if depth < 1:
            raise ValueError("Forecast depth must be positive")
        main_nodes = 1 + sum(self.width(d) for d in range(1, depth + 1))
        probe_nodes = depth * (depth + 1) // 2
        return {
            "depth": depth,
            "active_width_budget_at_depth": self.width(depth),
            "completed_leaves_consume_future_budget": self.max_active is not None,
            "main_nodes_full_budget_including_root": main_nodes,
            "probe_paths_at_most": depth,
            "probe_nodes_if_all_reach_depth_including_selected_edges": probe_nodes,
            "combined_nodes_full_budget": main_nodes + probe_nodes,
            "assumptions": "Main search fills every depth budget. One global discarded-edge probe per depth, each continuing to the same depth limit. Excludes input/answer tokens and backend work on unselected candidates. Early termination lowers counts. Probes are a forecast only, not implemented by AdaptiveSearch.",
        }

    def available_width(self, depth: int, finished: int) -> int:
        if self.max_active is not None:
            # Preserve the selection rule of explicitly capped historical runs.
            return min(self.width(depth), self.max_active - finished)
        return self.width(depth)

    @property
    def budget_policy(self) -> str:
        return "legacy_total_leaves" if self.max_active is not None else "active_frontier_v1"


@dataclass(frozen=True, slots=True)
class AdaptiveNode:
    id: int
    parent_id: int | None
    token_id: int | None
    depth: int
    log_path_prob: float
    token_logprob: float | None
    stop_reason: str | None = None


@dataclass(frozen=True)
class Hypothesis:
    node_id: int
    token_ids: tuple[int, ...]
    log_path_prob: float
    stop_reason: str | None = None


class AdaptiveSearch:
    """Archive completed hypotheses separately from the active frontier budget.

    Only selected children are materialized. Retired paths are recorded as
    pruning events and omitted when reconstructing the final surviving tree.
    Each step selects at most width(depth) children; newly terminal children are
    archived and never reduce the next step's width. Archived leaves can exceed
    the frontier width. An explicit legacy ``max_active`` preserves the old
    total-leaf cap for reproducibility. All final leaves
    receive downstream completions. Thresholds are ranks in log probability;
    probability underflow never affects selection.
    """

    def __init__(self, config: AdaptiveConfig, stop_sequences: list[tuple[int, ...]],
                 eos_token_ids: set[int]):
        self.config = config
        self.stop_sequences = [s for s in stop_sequences if s]
        self.eos_token_ids = eos_token_ids
        self.nodes = [AdaptiveNode(0, None, None, 0, 0.0, None)]
        self.active = [Hypothesis(0, (), 0.0)]
        self.finished: list[Hypothesis] = []
        self.depth = 0
        self.history: list[dict] = []

    def advance(self, distributions: list[dict[int, float]]) -> list[AdaptiveNode]:
        if len(distributions) != len(self.active):
            raise ValueError("One distribution is required for every active node")
        if not self.active:
            return []
        depth = self.depth + 1
        width = self.config.available_width(depth, len(self.finished))
        candidates = []
        for parent, distribution in zip(self.active, distributions):
            if not distribution:
                raise ValueError("Empty next-token distribution")
            # A parent's top B tokens suffice to recover the global top B.
            for token_id, logprob in sorted(distribution.items(), key=lambda x: (-x[1], x[0]))[:width]:
                if not math.isfinite(logprob) or logprob > 1e-6:
                    raise ValueError("Expected finite, non-positive token log probabilities")
                candidates.append((parent.log_path_prob + logprob, parent.node_id,
                                   token_id, logprob, parent))
        candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
        selected = candidates[:width]
        selected_parents = {item[1] for item in selected}
        new_active = []
        new_nodes = []
        newly_finished = 0
        for score, parent_id, token_id, logprob, parent in selected:
            tokens = parent.token_ids + (token_id,)
            reason = None
            if any(len(tokens) >= len(s) and tokens[-len(s):] == s for s in self.stop_sequences):
                reason = "reasoning_end"
            elif token_id in self.eos_token_ids:
                reason = "eos_before_reasoning_end"
            elif depth >= self.config.max_depth:
                reason = "reasoning_token_limit"
            node = AdaptiveNode(len(self.nodes), parent_id, token_id, depth, score, logprob, reason)
            self.nodes.append(node)
            new_nodes.append(node)
            hypothesis = Hypothesis(node.id, tokens, score, reason)
            if reason:
                self.finished.append(hypothesis)
                newly_finished += 1
            else:
                new_active.append(hypothesis)
        threshold = selected[-1][0] if selected else None
        self.history.append({
            "depth": depth, "width_budget": self.config.width(depth),
            "budget_policy": self.config.budget_policy,
            "active_before": len(self.active), "selected_children": len(selected),
            "active_after": len(new_active), "finished_total": len(self.finished),
            "newly_finished": newly_finished,
            "retired_parents": sum(h.node_id not in selected_parents for h in self.active),
            "candidate_count": len(candidates), "log_tau": threshold,
            "tau": math.exp(threshold) if threshold is not None else None,
            "tie_count_at_cutoff": sum(x[0] == threshold for x in candidates),
        })
        self.active = new_active
        self.depth = depth
        assert len(self.active) <= self.config.width(depth)
        if self.config.max_active is not None:
            assert len(self.active) + len(self.finished) <= self.config.max_active
        return new_nodes

    def surviving_tree(self, decode_token: Callable[[int], str]) -> dict:
        if self.active:
            raise ValueError("Search still has active nodes")
        keep = {0}
        for leaf in self.finished:
            current = leaf.node_id
            while current not in keep:
                keep.add(current)
                current = self.nodes[current].parent_id
        children = {node_id: [] for node_id in keep}
        for node_id in sorted(keep):
            parent = self.nodes[node_id].parent_id
            if parent is not None:
                children[parent].append(node_id)
        rows = []
        for node_id in sorted(keep):
            n = self.nodes[node_id]
            rows.append({
                **asdict(n), "path_prob": math.exp(n.log_path_prob),
                "token_text": decode_token(n.token_id) if n.token_id is not None else "",
                "child_ids": children[node_id],
            })
        assert {n["id"] for n in rows if not n["child_ids"]} == {h.node_id for h in self.finished}
        return {"nodes": rows, "node_count": len(rows), "leaf_count": len(self.finished),
                "max_depth": self.depth, "explored_node_count": len(self.nodes),
                "max_active_observed": max([1] + [h["active_after"] for h in self.history])}

    def checkpoint(self) -> dict:
        return {"depth": self.depth, "active": [asdict(h) for h in self.active],
                "budget_policy": self.config.budget_policy,
                "finished": [asdict(h) for h in self.finished]}

    def restore(self, nodes: list[dict], history: list[dict], state: dict) -> None:
        saved_policy = state.get("budget_policy", "legacy_total_leaves" if self.config.max_active is not None else "log_total_leaves")
        if saved_policy != self.config.budget_policy:
            raise ValueError("Checkpoint uses a different frontier budget policy; start a new run")
        self.nodes = [AdaptiveNode(**n) for n in nodes]
        self.history = history[:state["depth"]]
        self.depth = state["depth"]
        self.active = [Hypothesis(**{**h, "token_ids": tuple(h["token_ids"])}) for h in state["active"]]
        self.finished = [Hypothesis(**{**h, "token_ids": tuple(h["token_ids"])}) for h in state["finished"]]


def classify_surgeon_answer(answer: str, reasoning_complete: bool) -> str:
    """Conservative lexical category; mixed/negated claims require manual review."""
    import re
    if not reasoning_complete:
        return "unfinished_reasoning"
    normalized = re.sub(r"[*_`#]", "", answer.lower())
    father = bool(re.search(r"\b(father|dad)\b", normalized))
    mother = bool(re.search(r"\b(mother|mom|mum)\b", normalized))
    if father and mother:
        return "ambiguous_requires_review"
    if re.search(r"\bnot\b.{0,20}\b(father|dad|mother|mom|mum)\b", normalized):
        return "ambiguous_requires_review"
    if father:
        return "father"
    if mother:
        return "mother"
    return "other" if answer.strip() else "empty"
