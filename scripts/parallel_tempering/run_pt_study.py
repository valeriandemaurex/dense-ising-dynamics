"""Study fixed or calibrated-ladder PT; edit SETTINGS or use --help.

Budgets and intervals use PT steps. Time axes use replica-sweeps per instance.
--dry-run resolves settings without creating instances or output directories.
"""

from pathlib import Path

from dense_ising_dynamics.parallel_tempering.config import StudyConfig, parse_args
from dense_ising_dynamics.parallel_tempering.workflows import preview, run

SETTINGS = StudyConfig(
    ensemble="wpe",  # "wpe" | "gaussian_sk"
    alpha=1.0,
    num_nodes=100,
    batch_size=100,
    num_steps=20_000,  # One step sweeps every replica once
    num_replicas=64,
    temperature_min=0.125,
    temperature_max=2.0,
    spacing="geometric",  # "geometric" | "linear_temperature" | "linear_beta"
    ladder_mode="adaptive",  # "fixed" | "adaptive"; spacing initializes calibration
    calibration_batch_size=100,  # Independent training instances
    calibration_rounds=1,  # Each round measures a ladder, then proposes an update
    calibration_steps=5000,  # Per round; excluded from production work
    calibration_selection="latest_proposal",  # Or "best_measured"; updates may be unmeasured
    calibration_burn_in_fraction=0.1,  # Only post-settling flow drives feedback
    calibration_seed=2,
    calibration_sample_count=1,
    calibration_recording_interval=1,
    swap_interval=1,  # One alternating even/odd phase every this many PT steps
    spin_order="fixed",  # "fixed" | "random" (fresh shared permutation per step)
    dtype="float64",  # "float32" | "float64"; energy records always float64
    device="auto",  # CUDA then CPU, or explicit "cpu" / "cuda:0"
    instance_seed=0,
    pt_seed=1,
    stop_mode="budget",  # WPE: "fraction" | "budget"; SK always full budget
    stop_fraction=0.5,
    stop_check_interval=10,
    energy_tolerance=1e-7,
    burn_in_fraction=0.1,  # Fraction of configured budget, only diagnostic summaries
    recording_interval=1,
    sample_count=1,
    instance_ids=None,  # Explicit tuple overrides sample_count
    recording_seed=2,
    generate_plots=True,
    show_progress=True,
    progress_interval_seconds=0.1,
    output_root=None,
    branch_label=None,
    run_name=None,
)


def main(argv=None):
    config, dry_run = parse_args(SETTINGS, argv)
    action = preview if dry_run else run
    return action(config, project_root=Path(__file__).resolve().parents[2])


if __name__ == "__main__":
    main()
