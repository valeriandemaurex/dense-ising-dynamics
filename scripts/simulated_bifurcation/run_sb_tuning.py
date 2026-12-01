"""Tune dSB at one size. Edit SETTINGS or use CLI overrides; --dry-run previews."""

from pathlib import Path

from dense_ising_dynamics.simulated_bifurcation.tuning import preview, run
from dense_ising_dynamics.simulated_bifurcation.tuning_config import (
    CategoricalSearchSpec,
    SearchSpec,
    TuningConfig,
    parse_args,
)

SETTINGS = TuningConfig(
    ensemble="wpe",  # "wpe" | "gaussian_sk"; SK minimizes mean best energy per spin
    num_nodes=200,
    alpha=1.0,  # WPE only
    batch_size=100,
    validation_batch_size=100,
    num_steps=50_000,  # Total updates across all restart attempts, per candidate/instance
    dt=0.5,
    coupling_gain_search=SearchSpec(0.1, 3.0, "log"),  # g in g/(J_rms*sqrt(N))
    restart_interval_search=CategoricalSearchSpec(
        # Updates; one choice fixes it; None is one anneal across the budget.
        choices=(100, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 50000),
    ),
    # Initial candidate from the paper's tuning run, not its selected winner.
    coupling_gain=0.5,
    restart_interval=1000,
    initial_preset=True,
    configs_per_batch=8,
    n_batches=50,  # Includes preset and startup trials: 400 candidates total
    n_startup_trials=40,
    validation_top_k=4,  # Distinct valid configurations; winner chosen on validation
    instance_seed=0,
    initialization_seed=1,
    validation_instance_seed=2,
    validation_initialization_seed=3,
    sampler_seed=4,
    dtype="float64",  # Or "float32"; energy checks always use float64
    device="auto",  # CUDA if available, otherwise CPU; also "cuda:0", "cpu"
    energy_tolerance=1e-7,  # WPE absolute total-energy excess, strict inequality
    retirement_interval=100,  # WPE compaction cadence; None disables; studies retain instances
    stop_check_interval=10,  # Host polls; energy checked every update
    generate_plots=True,
    show_progress=True,
    output_root=None,  # results/<branch>/sb_tuning/<date>/<unique-run>/
    branch_label=None,
    run_name=None,
)


def main(argv=None):
    config, dry = parse_args(SETTINGS, argv)
    project_root = Path(__file__).resolve().parents[2]
    if dry:
        preview(config, project_root=project_root)
    else:
        run(config, project_root=project_root)


if __name__ == "__main__":
    main()
