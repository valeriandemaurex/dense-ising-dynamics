"""WPE time-to-solution and Gaussian SK energy-quality studies.

Edit SETTINGS below, or override values with --help's command-line options.
Use --dry-run to inspect the resolved size/budget/parameter setup without running.
"""

from pathlib import Path

from dense_ising_dynamics.scaling import Ladder, RunConfig, parse_args
from dense_ising_dynamics.scaling.runner import preview, run

# Paper equation and integration settings; sizes and budgets remain configurable.
SETTINGS = RunConfig(
    ensemble="wpe",  # "wpe" | "gaussian_sk"
    sizes=Ladder(25, 1600, 16, "log"),  # or (25, 50, 100); spacing: "linear" | "log"
    budgets=200_000_000,  # constant; or one integer per size
    # For a budget ladder instead: budgets=Ladder(1000, 100000, spacing="log")
    # Its count defaults to the number of resolved sizes; spacing also accepts "linear".
    # WPE ladders snap to sizes with exact M/N = alpha and drop duplicates.
    # Manual sizes must be compatible; fractions such as alpha=1/3 are supported.
    alpha=1.0,  # WPE only; generator rounding itself is unchanged
    batch_size=100,  # Original batch; WPE retirement shrinks active instances
    dtype="float64",  # "float32" | "float64"
    device="auto",  # "auto" (CUDA then CPU) | "cpu" | "cuda[:index]"
    instance_seed=0,
    initialization_seed=1,
    # Scalars mean no sweep. Any two may instead be tuples or Ladder objects.
    # Example joint sweep: delta=(0.8, 1.0, 1.2), rho=Ladder(0.4, 0.6, 3, "linear")
    # Log ladders require positive endpoints; bounds must hold at every size.
    chi=0.0,
    kappa=50.0,
    gamma=0.02,
    delta=1.0,  # Threshold coefficient; effective threshold = delta * N**(-rho)
    eta=1.0,
    zeta=0.5,
    rho=0.5,  # Threshold size exponent; 0.5 gives inverse-square-root scaling
    integrator="fixed",  # Paper integration; "adaptive" is also available
    dt=0.5,  # Fixed Euler only
    h0=0.01,  # Adaptive Euler settings
    nu=0.0,
    epsilon=1e-12,
    dt_min=1e-4,
    dt_max=0.5,
    evaluation_mode="pooled_any_member",  # "pooled_any_member" | "best_single_config"
    # Single-configuration runs use the same simple path for either mode.
    time_metric="integration_steps",  # Paper scaling metric; or "ode_time"
    retirement_interval=100,  # WPE compaction cadence; None disables; studies retain instances
    stop_check_interval=10,  # WPE host stopping polls; energy EVERY step
    band_half_width=0.25,  # Paper quartiles; stop when 75% are solved, within budget
    energy_tolerance=1e-7,  # WPE strict absolute total-energy excess
    generate_plots=True,  # CLI: --plots | --no-plots
    show_progress=True,  # CLI: --progress | --no-progress
    progress_interval_seconds=0.1,  # Minimum display refresh interval; WPE only at stopping polls
    save_couplings=False,  # --save-couplings: lossless packed instance archive
    output_root=None,  # None: this repository's private results/
    branch_label=None,  # Required on detached HEAD; otherwise Git branch
    run_name=None,  # None: unique timestamp/identifier; never overwrite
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
