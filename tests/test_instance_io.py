"""Exact instance replay and opt-in workflow storage."""

import importlib
import json
from dataclasses import fields, replace

import pytest
import torch

from dense_ising_dynamics.dynamics import AdaptiveEuler, BaselineSpinMemory, search
from dense_ising_dynamics.instance_io import load_instances, save_instances
from dense_ising_dynamics.instances import generate_gaussian_sk, generate_wpe
from dense_ising_dynamics.parallel_tempering import run_parallel_tempering


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("ensemble", ["gaussian_sk", "wpe"])
def test_exact_round_trip(tmp_path, device, dtype, ensemble):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    generator = generate_wpe if ensemble == "wpe" else generate_gaussian_sk
    batch = generator(
        num_spins=7,
        batch_size=3,
        device=device,
        dtype=dtype,
        seed=37,
        **({"alpha": 0.5} if ensemble == "wpe" else {}),
    )
    directory = tmp_path / "instances"
    save_instances(directory, batch)
    for destination in dict.fromkeys(("cpu", device)):
        restored = load_instances(directory, device=destination)
        assert type(restored) is type(batch)
        for field in fields(batch):
            before, after = getattr(batch, field.name), getattr(restored, field.name)
            if isinstance(before, torch.Tensor):
                assert after.dtype == before.dtype
                assert after.device.type == destination
                assert torch.equal(before.cpu(), after.cpu())
            else:
                assert before == after
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["instance_ids"] == [0, 1, 2]
    data = torch.load(directory / "instance_000001.pt", weights_only=True)
    expected = torch.cat([batch.couplings[1, i, i + 1 :].cpu() for i in range(6)])
    assert torch.equal(data["upper_triangle"], expected)
    with pytest.raises(FileExistsError):
        save_instances(directory, batch)


@pytest.mark.parametrize(
    "damage", ["manifest", "version", "packing", "file", "dtype", "order", "length", "nan"]
)
def test_reject_incomplete_or_incompatible(tmp_path, damage):
    directory = tmp_path / "instances"
    batch = generate_gaussian_sk(
        num_spins=3, batch_size=2, dtype=torch.float64, device="cpu", seed=2
    )
    save_instances(directory, batch)
    manifest_path = directory / "manifest.json"
    path = directory / "instance_000001.pt"
    if damage == "manifest":
        manifest_path.unlink()
    elif damage in ("version", "packing"):
        manifest = json.loads(manifest_path.read_text())
        manifest["format_version" if damage == "version" else "packing"] = "unsupported"
        manifest_path.write_text(json.dumps(manifest))
    elif damage == "file":
        path.unlink()
    else:
        data = torch.load(path, weights_only=True)
        if damage == "dtype":
            data["upper_triangle"] = data["upper_triangle"].float()
        elif damage == "order":
            data["instance_id"] = 0
        elif damage == "length":
            data["upper_triangle"] = data["upper_triangle"][:1]
        else:
            data["upper_triangle"][0] = torch.nan
        torch.save(data, path)
    with pytest.raises(ValueError):
        load_instances(directory)


def test_writer_failure_does_not_publish_manifest(tmp_path, monkeypatch):
    batch = generate_gaussian_sk(
        num_spins=3, batch_size=2, dtype=torch.float64, device="cpu", seed=2
    )
    save = torch.save
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("disk full")
        return save(*args, **kwargs)

    monkeypatch.setattr(torch, "save", fail_second)
    directory = tmp_path / "instances"
    with pytest.raises(OSError, match="disk full"):
        save_instances(directory, batch)
    assert not (directory / "manifest.json").exists()
    with pytest.raises(ValueError, match="incomplete"):
        load_instances(directory)


@pytest.mark.parametrize("solver", ["baseline", "pt"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("ensemble", ["gaussian_sk", "wpe"])
def test_loaded_instances_replay_solver_results(tmp_path, solver, dtype, ensemble):
    generator = generate_wpe if ensemble == "wpe" else generate_gaussian_sk
    batch = generator(
        num_spins=5,
        batch_size=3,
        device="cpu",
        dtype=dtype,
        seed=37,
        **({"num_constraints": 3} if ensemble == "wpe" else {}),
    )
    directory = tmp_path / "instances"
    rng = torch.random.get_rng_state().clone()
    original = batch.couplings.clone()
    save_instances(directory, batch)
    restored = load_instances(directory)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert torch.equal(original, batch.couplings)
    if ensemble == "wpe":
        assert restored.requested_alpha is None
        assert restored.num_constraints == 3 and restored.realized_alpha == 3 / 5

    def solve(data):
        options = {"num_steps": 12, "seed": 9}
        if ensemble == "wpe":
            options.update(
                target_energy=data.planted_energy,
                planted_spins=data.planted_spins,
                stop_fraction=None,
            )
        if solver == "pt":
            return run_parallel_tempering(
                data.couplings, temperatures=torch.tensor([0.5, 1.0, 2.0]), **options
            )
        return search(
            data.couplings,
            model=BaselineSpinMemory(
                chi=[0.0, 0.5], kappa=1.0, gamma=0.02, delta=0.04, zeta=0.0, eta=1.0, rho=0.0
            ),
            integrator=AdaptiveEuler(0.01, 0.0, 1e-12, 1e-4, 0.5),
            accumulate_time=True,
            track_best=True,
            record_best_spins=True,
            **options,
        )

    before, after = solve(batch), solve(restored)
    assert before.executed_steps == after.executed_steps
    assert before.stop_reason == after.stop_reason
    for field in fields(before):
        value = getattr(before, field.name)
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(
                value, getattr(after, field.name), rtol=0, atol=0, equal_nan=True
            )


@pytest.mark.parametrize("workflow", ["scaling", "study", "activity"])
@pytest.mark.parametrize("ensemble", ["gaussian_sk", "wpe"])
@pytest.mark.parametrize("enabled", [False, True])
def test_workflow_archive(tmp_path, monkeypatch, capsys, workflow, ensemble, enabled):
    config_module = importlib.import_module(f"dense_ising_dynamics.{workflow}.config")
    runner = importlib.import_module(f"dense_ising_dynamics.{workflow}.runner")
    options = {
        "ensemble": ensemble,
        "device": "cpu",
        "dtype": "float64",
        "batch_size": 2,
        "show_progress": False,
        "output_root": tmp_path,
        "run_name": "test",
        "branch_label": "test",
    }
    if workflow == "scaling":
        options.update(sizes=(4, 6), budgets=2, generate_plots=False)
    else:
        options.update(num_nodes=4, num_steps=2)
        if workflow == "study":
            options.update(spin_count=0, memory_count=0, sample_count=0, generate_plots=False)
        else:
            options.update(burn_in_steps=0, chunk_steps=1)
    config = config_module.RunConfig(**options)
    assert config.save_couplings is False
    config, dry = config_module.parse_args(
        config, ["--save-couplings" if enabled else "--no-save-couplings", "--dry-run"]
    )
    assert dry and config.save_couplings == enabled
    opposite, _ = config_module.parse_args(
        replace(config, save_couplings=True), ["--no-save-couplings"]
    )
    assert not opposite.save_couplings
    preview = runner.preview(config)
    capsys.readouterr()
    assert not list(tmp_path.iterdir())
    sizes = (4, 6) if workflow == "scaling" else (4,)
    assert preview["packed_coupling_bytes_per_size"] == {
        str(n): 2 * n * (n - 1) // 2 * 8 for n in sizes
    }
    assert preview["total_packed_coupling_bytes"] == (
        sum(preview["packed_coupling_bytes_per_size"].values()) if enabled else 0
    )
    captured = []
    original = runner.search

    def search(couplings, **kwargs):
        captured.append(couplings.clone())
        # The complete archive must already be present when search starts.
        assert len(list(tmp_path.rglob("manifest.json"))) == (len(captured) if enabled else 0)
        return original(couplings, **kwargs)

    monkeypatch.setattr(runner, "search", search)
    location = runner.run(config)
    for n, expected in zip(sizes, captured, strict=True):
        directory = location / f"N{n}" if workflow == "scaling" else location
        if enabled:
            assert torch.equal(load_instances(directory / "instances").couplings, expected)
        else:
            assert not (directory / "instances").exists()
        if workflow == "study" or (workflow == "scaling" and ensemble == "gaussian_sk"):
            records = torch.load(directory / "records.pt", weights_only=True)
            spins = records["best_spins"].double()
            energy = -0.5 * torch.einsum("cbi,bij,cbj->cb", spins, expected, spins)
            torch.testing.assert_close(energy, records["best_energy"], rtol=1e-14, atol=1e-14)
            assert records["best_time"].shape == records["best_step"].shape
