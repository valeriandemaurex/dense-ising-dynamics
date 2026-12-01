"""Shared tuning objectives and finalist selection on small reference records."""

import torch

from dense_ising_dynamics._tuning import finalists, metrics, rank_key


def records(hits):
    hits = torch.tensor(hits, dtype=torch.int64)
    c, b = hits.shape
    return {
        "first_hit_step": hits,
        "best_energy": torch.zeros(c, b, dtype=torch.float64),
        "best_step": hits.clamp_min(0),
        "valid_configurations": torch.ones(c, dtype=torch.bool),
        "failure_step": torch.full_like(hits, -1),
    }


def test_wpe_count_dominates_speed_and_mean_breaks_ties():
    data = records([[100, 100, 100], [0, 0, -1], [10, 20, 90], [45, 50, 55], [-1, -1, -1]])
    rows = metrics(data, ensemble="wpe", num_nodes=2, budget=100)
    assert rows[0]["objective"] > rows[1]["objective"]
    assert rows[2]["mean_first_hit_step"] == 40
    assert rows[3]["mean_first_hit_step"] == 50
    assert rows[2]["objective"] > rows[3]["objective"]
    assert rows[4]["objective"] == 0
    assert rows[4]["mean_first_hit_step"] is None
    initial = metrics(records([[0, -1]]), ensemble="wpe", num_nodes=2, budget=0)[0]
    assert initial["objective"] == 1.5
    ranked = sorted(
        [dict(row, trial_number=i) for i, row in enumerate(rows)],
        key=lambda row: rank_key(row, "wpe"),
    )
    assert [row["trial_number"] for row in ranked] == [2, 3, 0, 1, 4]


def test_sk_energy_priority_exact_ties_and_deterministic_order():
    data = records([[90, 90], [1, 1], [5, 5], [5, 5]])
    data["best_energy"] = torch.tensor(
        [[-4.0, -2.0], [-4.0, -2.0 + 1e-10], [-4.0, -2.0], [-4.0, -2.0]], dtype=torch.float64
    )
    rows = metrics(data, ensemble="gaussian_sk", num_nodes=2, budget=100)
    rows = [dict(row, trial_number=i) for i, row in enumerate(rows)]
    assert rows[0]["objective"] == -1.5
    ordered = sorted(rows, key=lambda row: rank_key(row, "gaussian_sk"))
    assert [row["trial_number"] for row in ordered] == [2, 3, 0, 1]


def test_finalists_are_distinct_valid_and_respect_limit_and_tie_order():
    parameters = {"coupling_gain": 0.7, "restart_interval": 100}
    rows = [
        dict(parameters, trial_number=i, valid=True, solved_count=2, mean_first_hit_step=3)
        for i in range(4)
    ]
    rows[1].update(coupling_gain=0.5, valid=False)
    rows[3]["restart_interval"] = 50
    for limit, expected in [(8, [0, 3]), (1, [0])]:
        selected = finalists(rows[::-1], ensemble="wpe", top_k=limit, parameters=parameters)
        assert [row["trial_number"] for row in selected] == expected
    assert finalists([rows[1]], ensemble="wpe", top_k=8, parameters=parameters) == []
