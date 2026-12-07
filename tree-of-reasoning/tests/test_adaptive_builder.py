import math

import pytest

from src.tree.adaptive_builder import AdaptiveConfig, AdaptiveSearch, classify_surgeon_answer


def test_logarithmic_budget_has_no_default_cap():
    cfg = AdaptiveConfig()
    assert cfg.width(0) == 16
    assert cfg.width(10) == 22
    assert cfg.width(100) == 36
    assert cfg.width(1000) == 53
    assert cfg.width(8000) == 70
    assert AdaptiveConfig(width_growth=16).width(8000) > cfg.width(8000)
    assert AdaptiveConfig(max_active=50).width(8000) == 50


def test_uncapped_search_can_retain_more_than_fifty_hypotheses():
    cfg = AdaptiveConfig(initial_width=60, width_growth=0, max_depth=2)
    search = AdaptiveSearch(cfg, [(100,)], set())
    search.advance([{i: math.log(1/65) for i in range(65)}])
    assert len(search.active) == 60
    search.advance([{100: 0.0} for _ in search.active])
    assert search.surviving_tree(str)['leaf_count'] == 60


def test_completed_hypotheses_do_not_reduce_future_frontier():
    cfg = AdaptiveConfig(initial_width=3, width_growth=0, max_depth=3)
    search = AdaptiveSearch(cfg, [(9,)], set())
    search.advance([{1: math.log(.6), 2: math.log(.3), 9: math.log(.1)}])
    search.advance([{3: math.log(.5), 4: math.log(.5)} for _ in search.active])
    assert len(search.active) == 3 and len(search.finished) == 1
    search.advance([{9: 0.0} for _ in search.active])
    assert len(search.finished) == 4 > cfg.width(3)
    assert search.surviving_tree(str)['leaf_count'] == 4
    assert cfg.available_width(1000, finished=10000) == 3


def test_uncapped_checkpoint_preserves_archived_leaves_and_rejects_old_policy():
    from dataclasses import asdict
    cfg = AdaptiveConfig(initial_width=3, width_growth=0, max_depth=3)
    search = AdaptiveSearch(cfg, [(9,)], set())
    search.advance([{1: math.log(.6), 2: math.log(.3), 9: math.log(.1)}])
    state = search.checkpoint()
    nodes = [asdict(n) for n in search.nodes]
    resumed = AdaptiveSearch(cfg, [(9,)], set())
    resumed.restore(nodes, search.history, state)
    for runner in [search, resumed]:
        runner.advance([{3: math.log(.5), 4: math.log(.5)} for _ in runner.active])
        runner.advance([{9: 0.0} for _ in runner.active])
    assert search.surviving_tree(str) == resumed.surviving_tree(str)
    state.pop('budget_policy')
    with pytest.raises(ValueError, match='budget policy'):
        AdaptiveSearch(cfg, [(9,)], set()).restore(nodes, [], state)


def test_forecast_counts_global_probe_once_per_depth():
    cfg = AdaptiveConfig(initial_width=3, width_growth=0)
    f = cfg.forecast(4)
    assert f['active_width_budget_at_depth'] == 3
    assert f['completed_leaves_consume_future_budget'] is False
    assert f['main_nodes_full_budget_including_root'] == 13
    assert f['probe_paths_at_most'] == 4
    assert f['probe_nodes_if_all_reach_depth_including_selected_edges'] == 10
    assert f['combined_nodes_full_budget'] == 23
    for growth in [float('nan'), float('inf'), -1]:
        with pytest.raises(ValueError):
            AdaptiveConfig(width_growth=growth)


def test_global_probability_selection_and_terminal_budget():
    search = AdaptiveSearch(AdaptiveConfig(max_active=3, initial_width=3, max_depth=4), [(9,)], {0})
    search.advance([{1: math.log(.6), 2: math.log(.3), 9: math.log(.1)}])
    assert len(search.active) == 2 and len(search.finished) == 1
    search.advance([{3: math.log(.9), 4: math.log(.1)}, {3: math.log(.5), 4: math.log(.5)}])
    assert [h.token_ids for h in search.active] == [(1, 3), (2, 3)]
    assert search.history[-1]["log_tau"] == pytest.approx(math.log(.15))
    search.advance([{9: 0.0}, {9: 0.0}])
    assert not search.active and len(search.finished) == 3
    tree = search.surviving_tree(str)
    assert tree["leaf_count"] == 3
    assert tree["max_active_observed"] <= 3


def test_retired_paths_are_pruned_from_final_tree():
    search = AdaptiveSearch(AdaptiveConfig(max_active=2, initial_width=2, max_depth=3), [(9,)], {0})
    search.advance([{1: math.log(.9), 2: math.log(.1)}])
    retired_id = search.active[1].node_id
    search.advance([{3: math.log(.6), 4: math.log(.4)}, {5: math.log(.9), 6: math.log(.1)}])
    assert search.history[-1]["retired_parents"] == 1
    search.advance([{9: 0.0}, {9: 0.0}])
    tree = search.surviving_tree(str)
    assert retired_id not in {n["id"] for n in tree["nodes"]}
    assert {n["id"] for n in tree["nodes"] if not n["child_ids"]} == {h.node_id for h in search.finished}


def test_multitoken_delimiter_eos_and_limit_are_distinct():
    search = AdaptiveSearch(AdaptiveConfig(max_active=3, initial_width=3, max_depth=2), [(8, 9)], {0})
    search.advance([{8: math.log(.5), 1: math.log(.3), 0: math.log(.2)}])
    search.advance([{9: 0.0}, {2: 0.0}])
    assert {h.stop_reason for h in search.finished} == {
        "reasoning_end", "eos_before_reasoning_end", "reasoning_token_limit"}


def test_rank_selection_survives_probability_underflow_and_ties():
    search = AdaptiveSearch(AdaptiveConfig(max_active=2, initial_width=2, max_depth=2), [], set())
    search.advance([{1: -1000.0, 2: -1000.0, 3: -1000.0}])
    assert [h.token_ids for h in search.active] == [(1,), (2,)]
    assert search.history[-1]["tau"] == 0.0
    search.advance([{1: 0.0}, {2: 0.0}])
    assert len(search.finished) == 2


def test_checkpoint_roundtrip_matches_uninterrupted_search():
    from dataclasses import asdict
    cfg = AdaptiveConfig(max_active=2, initial_width=2, max_depth=4)
    original = AdaptiveSearch(cfg, [(9,)], {0})
    original.advance([{1: math.log(.8), 2: math.log(.2)}])
    restored = AdaptiveSearch(cfg, [(9,)], {0})
    restored.restore([asdict(n) for n in original.nodes], original.history, original.checkpoint())
    for search in [original, restored]:
        search.advance([{9: 0.0}, {9: 0.0}])
    assert original.surviving_tree(str) == restored.surviving_tree(str)


def test_mixed_and_unfinished_answers_are_not_false_positive_fathers():
    assert classify_surgeon_answer("The surgeon is his father.", True) == "father"
    assert classify_surgeon_answer("The surgeon is his mother, not his father.", True) == "ambiguous_requires_review"
    assert classify_surgeon_answer("The surgeon is not his father.", True) == "ambiguous_requires_review"
    assert classify_surgeon_answer("The surgeon is his mother.", True) == "mother"
    assert classify_surgeon_answer("father", False) == "unfinished_reasoning"
