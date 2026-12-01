"""Study one baseline dynamics configuration and its sampled trajectories.

Edit SETTINGS, or use --help for CLI overrides. --dry-run creates no outputs.
"""

from pathlib import Path

from dense_ising_dynamics.study import RunConfig, parse_args
from dense_ising_dynamics.study.runner import preview, run

SETTINGS = RunConfig(
    ensemble="wpe",  # "wpe" | "gaussian_sk"
    num_nodes=100,
    alpha=1.0,  # WPE only
    batch_size=100,
    num_steps=20_000,
    dtype="float64",  # "float32" | "float64"
    device="auto",  # CUDA when available, otherwise CPU; or explicit "cpu" / "cuda:0"
    instance_seed=0,
    initialization_seed=1,  # Uniform [-1,1] spins; memories start at zero
    chi=0.0,
    kappa=50.0,
    gamma=0.02,
    delta=1.0,  # Threshold coefficient; effective threshold = delta * N**(-rho)
    eta=1.0,
    zeta=0.5,
    rho=0.5,  # Threshold size exponent; 0.5 gives inverse-square-root scaling
    integrator="fixed",  # Paper integration; "adaptive" is also available
    dt=0.5,  # Fixed Euler
    h0=0.01,  # Adaptive Euler
    nu=0.0,
    epsilon=1e-12,
    dt_min=1e-4,
    dt_max=0.5,
    time_metric="ode_time",  # WPE stopping: "integration_steps" | "ode_time"
    stop_mode="fraction",  # WPE: "fraction" | "budget"; SK always full budget
    stop_fraction=0.5,  # WPE: (0,1]; reported percentile even in budget mode
    stop_check_interval=10,  # Host stopping polls; discrete energy is checked EVERY step
    energy_tolerance=1e-7,  # Strict absolute TOTAL-energy excess, WPE only
    ground_state_occupancy=False,  # WPE budget mode: post-hit totals, no trajectories required
    recording_interval=1,  # Snapshots; initialization and actual final step are also saved
    sample_count=1,
    instance_ids=None,  # Explicit tuple, e.g. (0, 3), overrides sample_count
    spin_count=50,  # Integer count or "all"; counts must fit the chosen size
    memory_count=50,  # Unique undirected pairs; integer count or "all"
    recording_seed=2,  # Independent from instance generation and initialization
    zoom_fraction=0.1,  # Fraction of executed steps, centered on the solution/best-energy event
    zoom_steps=None,  # Optional (start, end) override in integration steps
    generate_plots=True,
    show_progress=True,
    progress_interval_seconds=0.1,
    save_couplings=False,  # --save-couplings: lossless packed instance archive
    output_root=None,  # Repository results/<branch>/baseline_study/<date>/<unique-run>/
    branch_label=None,  # Required on detached HEAD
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
