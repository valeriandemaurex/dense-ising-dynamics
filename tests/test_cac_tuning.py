"""Batched cubic CAC tuning preserves candidate selection and persistence contracts."""

import json
from dataclasses import replace

import pytest
import torch

from dense_ising_dynamics.cac import CAC, search, tuning
from dense_ising_dynamics.cac.model import PARAMETERS
from dense_ising_dynamics.cac.tuning_config import (
    CategoricalSearchSpec,
    SearchSpec,
    TuningConfig,
    parse_args,
    resolve,
)

ALL_PARAMETERS = {*PARAMETERS, "restart_interval"}


def tiny(tmp_path, **changes):
    return replace(
        TuningConfig(
            num_nodes=6,
            batch_size=4,
            validation_batch_size=4,
            num_steps=17,
            configs_per_batch=3,
            n_batches=2,
            n_startup_trials=3,
            validation_top_k=2,
            restart_interval=5,
            restart_interval_search=CategoricalSearchSpec((3, 5, None)),
            output_root=tmp_path,
            show_progress=False,
            generate_plots=False,
        ),
        **changes,
    )


def test_defaults_and_preview(tmp_path):
    cfg = TuningConfig(output_root=tmp_path)
    assert cfg.num_steps == 5000 and cfg.dt == 0.05 and cfg.initialization_std == 1e-4
    assert cfg.restart_interval_search.choices == (100, 250, 500, 1000, 2000)
    parsed, dry = parse_args(
        cfg,
        [
            "--dry-run",
            "--coupling-gain-low",
            ".2",
            "--coupling-gain-high",
            ".8",
            "--restart-interval-choices",
            "none",
            "1000",
        ],
    )
    assert dry and parsed.coupling_gain_search == SearchSpec(0.2, 0.8, "log")
    tuning.preview(parsed)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("initialization_std", [1e-4, 1.0])
def test_candidates_match_standalone_and_records(tmp_path, ensemble, dtype, initialization_std):
    cfg = tiny(tmp_path, ensemble=ensemble, dtype=dtype, initialization_std=initialization_std)
    resolved = resolve(cfg)
    batch = tuning._generate(cfg, resolved, "train")
    parameters = [
        {
            "pump": 0.2,
            "coupling_gain": g,
            "target_squared_amplitude": 0.2,
            "control_rate": 0.05,
            "restart_interval": v,
        }
        for g, v in [(0.3, 3), (0.5, 5), (0.8, None)]
    ]
    rows, records = tuning.evaluate(batch, parameters, cfg, resolved, split="train")
    for i, p in enumerate(parameters):
        targets = (
            {}
            if ensemble == "gaussian_sk"
            else {"target_energy": batch.planted_energy, "planted_spins": batch.planted_spins}
        )
        single = search(
            batch.couplings,
            model=CAC(**{name: p[name] for name in PARAMETERS}),
            num_steps=cfg.num_steps,
            seed=resolved.seeds["train"]["initialization"],
            dt=cfg.dt,
            initialization_std=cfg.initialization_std,
            restart_interval=p["restart_interval"],
            stop_fraction=None,
            retirement_interval=cfg.retirement_interval,
            failure_policy="disqualify",
            **targets,
        )
        torch.testing.assert_close(records["best_energy"][i], single.best_energy[0])
        torch.testing.assert_close(records["best_step"][i], single.best_step[0])
        assert rows[i]["valid"]
        if ensemble == "wpe":
            torch.testing.assert_close(records["first_hit_step"][i], single.first_hit_step[0])
        else:
            assert rows[i]["objective"] == pytest.approx(float(single.best_energy.mean() / 6))


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
def test_end_to_end_registered_parameters_outputs_and_reconstruction(
    tmp_path, monkeypatch, ensemble
):
    import optuna

    create = optuna.create_study
    captured = []

    def make(**kwargs):
        s = create(**kwargs)
        ask = s.ask

        def checked():
            pending = [t for t in s.trials if t.state == optuna.trial.TrialState.RUNNING]
            assert all(set(t.params) == ALL_PARAMETERS for t in pending)
            return ask()

        monkeypatch.setattr(s, "ask", checked)
        captured.append(s)
        return s

    monkeypatch.setattr(optuna, "create_study", make)
    cfg = tiny(tmp_path, ensemble=ensemble, generate_plots=True, run_name="tune")
    path = tuning.run(cfg)
    summary = json.loads((path / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert len(summary["training_ranking"]) == 6
    assert len(summary["validation_ranking"]) == 2
    assert set(summary["winning_parameters"]) == ALL_PARAMETERS
    assert captured[0].trials[0].params == {
        "pump": 0.2,
        "coupling_gain": 0.7,
        "target_squared_amplitude": 0.2,
        "control_rate": 0.05,
        "restart_interval": 5,
    }
    for split in ["train", "validation"]:
        ranked = summary["training_ranking" if split == "train" else "validation_ranking"]
        by_id = {r["trial_number"]: r for r in ranked}
        for file in (path / "batches").glob(f"{split}_*.pt"):
            data = torch.load(file, weights_only=True)
            recomputed = tuning.metrics(data, ensemble=ensemble, num_nodes=6, budget=cfg.num_steps)
            for number, row in zip(data["trial_numbers"], recomputed, strict=True):
                assert by_id[number]["objective"] == pytest.approx(row["objective"])
        assert (path / ("training.csv" if split == "train" else "validation.csv")).exists()
    assert (
        summary["winner"]["trial_number"]
        == min(summary["validation_ranking"], key=lambda r: tuning.rank_key(r, ensemble))[
            "trial_number"
        ]
    )
    assert {p.name for p in (path / "figures").glob("*.png")} == {
        "training.png",
        "validation.png",
        "parameters.png",
    }
    with pytest.raises(FileExistsError):
        tuning.run(cfg)


def test_fixed_parameters_and_reproducible_proposals(tmp_path):
    cfg = tiny(
        tmp_path,
        pump_search=SearchSpec(0.2, 0.2),
        coupling_gain_search=SearchSpec(0.7, 0.7),
        target_squared_amplitude_search=SearchSpec(0.2, 0.2),
        control_rate_search=SearchSpec(0.05, 0.05),
        restart_interval_search=CategoricalSearchSpec((None,)),
        restart_interval=None,
    )
    a = tuning.run(replace(cfg, run_name="a"))
    b = tuning.run(replace(cfg, run_name="b"))
    first = json.loads((a / "summary.json").read_text())
    second = json.loads((b / "summary.json").read_text())

    def scientific(row):
        return {k: v for k, v in row.items() if k != "batch_wall_seconds"}

    assert [scientific(r) for r in first["training_ranking"]] == [
        scientific(r) for r in second["training_ranking"]
    ]
    assert scientific(first["winner"]) == scientific(second["winner"])
    assert len(first["validation_ranking"]) == 1


def test_validation_failures_do_not_fall_back_to_training(tmp_path, monkeypatch):
    original = tuning.evaluate

    def evaluate(*args, **kwargs):
        rows, records = original(*args, **kwargs)
        if kwargs["split"] == "validation":
            for row in rows:
                row.update(valid=False, objective=None)
        return rows, records

    monkeypatch.setattr(tuning, "evaluate", evaluate)
    path = tuning.run(tiny(tmp_path))
    result = json.loads((path / "summary.json").read_text())
    assert result["status"] == "no_valid_winner" and result["winner"] is None
    assert result["validation_failures"] == 2


def test_completed_batches_survive_interruption(tmp_path, monkeypatch):
    original = tuning.evaluate
    count = 0

    def evaluate(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(tuning, "evaluate", evaluate)
    with pytest.raises(KeyboardInterrupt):
        tuning.run(tiny(tmp_path))
    files = list(tmp_path.rglob("train_0000.pt"))
    assert len(files) == 1
    assert torch.load(files[0], weights_only=True)["best_energy"].shape == (3, 4)


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
def test_all_numerically_failed_candidates_have_no_winner(tmp_path, monkeypatch, ensemble):
    import importlib

    import optuna

    from dense_ising_dynamics.cac import State

    sm = importlib.import_module("dense_ising_dynamics.cac.search")

    def initialize(rng, b, n, reference, **kwargs):
        x = torch.full((b, n), 5.0, device=reference.device, dtype=reference.dtype)
        return State(x, torch.ones_like(x))

    monkeypatch.setattr(sm, "_initial_state", initialize)
    create = optuna.create_study
    studies = []

    def make(**kwargs):
        study = create(**kwargs)
        studies.append(study)
        return study

    monkeypatch.setattr(optuna, "create_study", make)
    cfg = tiny(
        tmp_path,
        ensemble=ensemble,
        n_batches=1,
        control_rate=1.0,
        pump_search=SearchSpec(0.2, 0.2),
        coupling_gain_search=SearchSpec(0.7, 0.7),
        target_squared_amplitude_search=SearchSpec(0.2, 0.2),
        control_rate_search=SearchSpec(1.0, 1.0),
        generate_plots=True,
    )
    path = tuning.run(cfg)
    summary = json.loads((path / "summary.json").read_text())
    assert summary["status"] == "no_valid_winner" and summary["winning_parameters"] is None
    assert (
        summary["training_failures"] == cfg.configs_per_batch and not summary["validation_ranking"]
    )
    assert all(t.state == optuna.trial.TrialState.FAIL for t in studies[0].trials)
    data = torch.load(path / "batches/train_0000.pt", weights_only=True)
    assert (data["failure_reason"] == 4).all() and (data["failure_step"] == 1).all()
