"""WPE time-to-solution and Gaussian SK energy-quality scaling with cubic CAC.

Edit SETTINGS below, or use --help for CLI overrides.
Use --dry-run to inspect the resolved setup without creating outputs.
"""

from pathlib import Path

from dense_ising_dynamics.cac.config import Ladder, ScalingConfig, parse_args
from dense_ising_dynamics.cac.workflows import preview, run

# Parameters selected for the paper's WPE comparison; grids remain configurable.
SETTINGS = ScalingConfig(
    ensemble="wpe",  # "wpe" | "gaussian_sk"
    sizes=Ladder(25, 1600, 16, "log"),  # Or (25, 50, 100); spacing: "linear" | "log"
    budgets=200_000_000,  # Total updates across attempts; constant or one integer per size
    # Or budgets=Ladder(1000, 100000, spacing="log"); "linear" also supported.
    # Budget ladder count defaults to the number of resolved sizes.
    # WPE size ladders snap to exact M/N = alpha and drop duplicates.
    # Manual sizes must be compatible; fractions such as alpha=1/3 are supported.
    alpha=1.0,  # WPE only
    batch_size=100,
    dtype="float64",  # "float64" | "float32"
    device="auto",  # "auto" (CUDA then CPU) | "cpu" | "cuda[:index]"
    instance_seed=0,
    initialization_seed=1,  # Gaussian amplitudes and unit controls
    # Selected at N=200, alpha=1; size-normalized feedback g/(J_rms*sqrt(N)).
    # Sweep at most two settings, including restart interval, using tuples or Ladder objects.
    # Example: coupling_gain=(0.3, 0.5), restart_interval=(500, 1000)
    # Spacing: "linear" | "log"; log ladders require positive endpoints.
    # dt and initialization_std stay scalar. Restart ladders round to distinct positive integers.
    pump=-7.718085805178716,  # Linear gain p
    coupling_gain=9.425926708394387,  # Normalized interaction gain g
    target_squared_amplitude=0.1669962741337,  # Squared target amplitude A
    control_rate=0.06937739916169286,  # Error-adaptation rate beta
    initialization_std=1e-4,  # Gaussian amplitude width; controls initialize to one
    dt=0.05,  # Fixed forward Euler step; not swept
    restart_interval=5000,  # Updates per attempt; None uses uninterrupted dynamics
    evaluation_mode="pooled_any_member",  # Or "best_single_config"
    # Pool earliest hits across configurations, or select the fastest at the upper fraction.
    # Single-configuration runs give the same result in either mode.
    time_metric="integration_steps",  # Paper scaling metric; or "ode_time"
    retirement_interval=100,  # WPE compaction cadence; None disables; studies retain instances
    stop_check_interval=10,  # WPE host stopping polls; energy checked EVERY update
    band_half_width=0.25,  # Paper quartiles; stop when 75% are solved, within budget
    # Plot quantiles at 0.5 +/- width; bands show instance variation, not confidence.
    # Width 0 targets 50%; 0.25 targets 75%; 0.5 targets all instances.
    energy_tolerance=1e-7,  # WPE strict absolute TOTAL-energy excess
    generate_plots=True,  # CLI: --plots | --no-plots
    show_progress=True,  # CLI: --progress | --no-progress
    progress_interval_seconds=0.1,  # Minimum display refresh interval
    output_root=None,  # Private results/<branch>/cac_scaling/<date>/<unique-run>/
    branch_label=None,  # Required on detached HEAD; otherwise Git branch
    run_name=None,  # Unique timestamp/identifier by default; never overwrite
)


def main(argv=None):
    config, dry_run = parse_args(SETTINGS, argv)
    project_root = Path(__file__).resolve().parents[2]
    if dry_run:
        preview(config, project_root=project_root)
    else:
        run(config, project_root=project_root)


if __name__ == "__main__":
    main()
