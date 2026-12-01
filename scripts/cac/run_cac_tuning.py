"""Tune cubic CAC at one size. Edit SETTINGS or use CLI overrides; --dry-run previews."""

from pathlib import Path

from dense_ising_dynamics.cac.tuning import preview, run
from dense_ising_dynamics.cac.tuning_config import (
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
    num_steps=5000,  # Total updates across all restart attempts, per candidate/instance
    initialization_std=1e-4,  # Gaussian amplitude width; controls initialize to one
    dt=0.05,
    # Optuna may jointly tune all five settings; the two-axis limit applies to scaling.
    pump_search=SearchSpec(-10.0, 10.0, "linear"),
    coupling_gain_search=SearchSpec(0.1, 10.0, "log"),  # g in g/(J_rms*sqrt(N))
    target_squared_amplitude_search=SearchSpec(0.01, 4.0, "log"),
    control_rate_search=SearchSpec(0.001, 1.0, "log"),
    restart_interval_search=CategoricalSearchSpec(
        # Updates; one choice fixes it; None uses uninterrupted dynamics.
        choices=(100, 250, 500, 1000, 2000, 5000),
    ),
    # Initial candidate from the paper's tuning run, not its selected winner.
    pump=0.2,  # Linear gain p
    coupling_gain=0.7,  # Normalized interaction gain g
    target_squared_amplitude=0.2,  # Squared target amplitude A
    control_rate=0.05,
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
    output_root=None,  # results/<branch>/cac_tuning/<date>/<unique-run>/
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
