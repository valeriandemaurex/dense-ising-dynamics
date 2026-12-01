"""WPE first-hit and Gaussian SK best-energy scaling with fixed or calibrated PT.

Edit SETTINGS or use --help. Budgets are PT steps; figures count replica-sweeps.
"""

from pathlib import Path

from dense_ising_dynamics.parallel_tempering.config import Ladder, ScalingConfig, parse_args
from dense_ising_dynamics.parallel_tempering.workflows import preview, run

SETTINGS = ScalingConfig(
    ensemble="wpe",  # "wpe" | "gaussian_sk"
    alpha=1.0,
    sizes=Ladder(25, 1600, 16, "log"),  # Also a scalar N or explicit tuple
    budgets=20_000,  # Common PT steps; tuple per size; or Ladder(1000, 20000, spacing="log")
    batch_size=100,
    num_replicas=64,
    temperature_min=0.125,
    temperature_max=2.0,
    spacing="geometric",  # "geometric" | "linear_temperature" | "linear_beta"
    ladder_mode="adaptive",  # "adaptive" recalibrates independently at each size
    calibration_batch_size=100,
    calibration_rounds=1,  # Each round measures a ladder, then proposes an update
    calibration_steps=5000,  # Per round; excluded from production work
    calibration_selection="latest_proposal",  # Or "best_measured"; updates may be unmeasured
    calibration_burn_in_fraction=0.1,
    calibration_seed=2,
    swap_interval=1,
    spin_order="fixed",  # "fixed" | "random"
    dtype="float64",  # "float32" | "float64"; energy records always float64
    device="auto",  # CUDA then CPU, or explicit CPU/CUDA device
    instance_seed=0,
    pt_seed=1,
    band_half_width=0.25,  # Paper quartiles; stop when 75% are solved, within budget
    retirement_interval=100,  # WPE compaction cadence; None disables; studies retain instances
    stop_check_interval=10,
    energy_tolerance=1e-7,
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
