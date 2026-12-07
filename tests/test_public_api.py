"""User-facing search invariants, with no model downloads or GPU dependencies."""

import json
import math

import pytest

from tree_of_reasoning import DemoBackend, TreeConfig, TreeLimitError, build_tree


class TableBackend:
    eos_token_ids = {0}

    def encode(self, text):
        return {"prompt": [10], "END": [8, 9]}[text]

    prepare_prompt = encode

    def decode(self, ids):
        return ":".join(map(str, ids))

    def next_token_logprobs(self, prefixes, *, top_k=None):
        distributions = []
        for prefix in prefixes:
            assert prefix[0] == 10  # Prefixes preserve exact token IDs.
            if len(prefix) == 1:
                row = {1: .6, 2: .3, 0: .1}
            elif prefix[-1] == 1:
                row = {0: .5, 3: .5}
            else:
                row = {0: .9, 3: .1}
            ranked = sorted(row, key=lambda t: (-row[t], t))[:top_k]
            distributions.append({t: math.log(row[t]) for t in ranked})
        return distributions


def test_tau_is_cumulative_and_does_not_expand_eos():
    result = build_tree("prompt", TableBackend(), TreeConfig(tau=.2, max_depth=2))
    root = result.tree["nodes"][0]
    children = [n for n in result.tree["nodes"] if n["parent_id"] == root["id"]]
    assert {n["token_id"] for n in children} == {1, 2}
    leaves = result.leaves
    assert sorted(n["path_prob"] for n in leaves) == pytest.approx([.27, .3, .3])
    assert {n["stop_reason"] for n in leaves} == {"max_depth", "eos"}
    assert result.tree["max_depth"] == 2


def test_pruned_root_and_exact_threshold_boundary():
    result = build_tree("prompt", TableBackend(), TreeConfig(tau=.9))
    assert result.tree["node_count"] == 1
    assert result.leaves[0]["stop_reason"] == "tau"
    result = build_tree("prompt", TableBackend(), TreeConfig(tau=.6, max_depth=1))
    assert [n["token_id"] for n in result.leaves] == [1]


@pytest.mark.parametrize("method", ["tau", "adaptive"])
def test_budget_raises_without_publishing_partial_output(method):
    with pytest.raises(TreeLimitError, match="max_nodes=2"):
        build_tree("prompt", TableBackend(), TreeConfig(method=method, max_nodes=2))


@pytest.mark.parametrize("method", ["tau", "adaptive"])
def test_multi_token_stop_preserves_tokens_and_does_not_reencode_paths(method):
    class Stops(TableBackend):
        def next_token_logprobs(self, prefixes, *, top_k=None):
            assert all(prefix in {(10,), (10, 8)} for prefix in prefixes)
            return [{8 if len(p) == 1 else 9: 0.0} for p in prefixes]

    result = build_tree("prompt", Stops(), TreeConfig(method=method, stop=("END",)))
    assert len(result.leaves) == 1
    assert result.leaves[0]["depth"] == 2
    assert result.leaves[0]["stop_reason"] == "stop_sequence"


def test_adaptive_reuses_existing_global_frontier_policy():
    result = build_tree("prompt", TableBackend(), TreeConfig(
        method="adaptive", initial_width=2, width_growth=0, max_depth=3,
    ))
    assert result.tree["max_active_observed"] <= 2
    assert result.tree["history"][0]["budget_policy"] == "active_frontier_v1"
    assert result.tree["history"][1]["selected_children"] == 2
    # All selected depth-2 nodes come from the more likely first parent.
    nodes = {n["id"]: n for n in result.tree["nodes"]}
    depth_two = [n for n in nodes.values() if n["depth"] == 2]
    assert {nodes[n["parent_id"]]["token_id"] for n in depth_two} == {1}
    assert all(n["stop_reason"] in {"eos", "max_depth"} for n in result.leaves)


@pytest.mark.parametrize("method", ["tau", "adaptive"])
def test_batch_size_does_not_change_the_tree(method):
    trees = [build_tree("prompt", TableBackend(), TreeConfig(
        method=method, batch_size=size, max_depth=3,
    )).tree for size in (1, 2, 16)]
    assert trees[0] == trees[1] == trees[2]


def test_json_roundtrip_and_exclusive_publication(tmp_path):
    result = build_tree("demo", DemoBackend(), TreeConfig(max_depth=3))
    path = result.save(tmp_path / "nested" / "tree.json")
    record = json.loads(path.read_text())
    assert record["schema_version"] == 1
    assert record["tree"]["node_count"] == len(record["tree"]["nodes"])
    with pytest.raises(FileExistsError):
        result.save(path)
    assert json.loads(path.read_text()) == record
    result.save(path, overwrite=True)
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("kwargs", [
    {"tau": 0}, {"tau": 1.1}, {"tau": float("nan")}, {"max_depth": 0},
    {"max_nodes": -1}, {"batch_size": True}, {"initial_width": 1.5},
    {"width_growth": float("inf")}, {"depth_scale": 0}, {"stop": "END"},
    {"stop": [""]}, {"method": "beam"},
])
def test_invalid_settings_fail_before_inference(kwargs):
    with pytest.raises(ValueError):
        TreeConfig(**kwargs)


@pytest.mark.parametrize("distribution", [{}, {0: float("nan")}, {0: .1}, {-1: 0.0},
                                          {1: math.log(.8), 2: math.log(.8)}])
def test_bad_backend_distributions_fail_clearly(distribution):
    class Broken(TableBackend):
        def next_token_logprobs(self, prefixes, *, top_k=None):
            return [distribution for _ in prefixes]
    with pytest.raises(ValueError, match="Backend"):
        build_tree("prompt", Broken())


def test_backend_must_return_a_distribution_per_prefix():
    class Broken(TableBackend):
        def next_token_logprobs(self, prefixes, *, top_k=None):
            return []
    with pytest.raises(ValueError, match="one distribution per prefix"):
        build_tree("prompt", Broken())
