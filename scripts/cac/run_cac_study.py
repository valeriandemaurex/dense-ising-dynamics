"""Study one cubic CAC configuration and its sampled restart trajectories.

Edit SETTINGS below, or use --help for CLI overrides.
Use --dry-run to inspect the resolved setup without creating outputs.
"""

from pathlib import Path

from dense_ising_dynamics.cac.config import StudyConfig, parse_args
from dense_ising_dynamics.cac.workflows import preview, run

# Parameters selected for the paper's WPE comparison; one full attempt by default.
SETTINGS = StudyConfig(
    ensemble="wpe",  # "wpe" | "gaussian_sk"
    num_nodes=100,
    alpha=1.0,  # WPE only
    batch_size=100,
    num_steps=5000,  # One full attempt; increase to observe restarts
    restart_interval=5000,  # Updates per attempt; None uses uninterrupted dynamics
    dtype="float64",  # "float64" | "float32"
    device="auto",  # CUDA if available, otherwise CPU; or explicit "cpu" / "cuda:0"
    instance_seed=0,
    initialization_seed=1,  # Gaussian amplitudes and unit controls
    # Selected at N=200, alpha=1; held fixed across paper benchmark sizes.
    pump=-7.718085805178716,  # Linear gain p
    coupling_gain=9.425926708394387,  # Normalized interaction gain g
    target_squared_amplitude=0.1669962741337,  # Squared target amplitude A
    control_rate=0.06937739916169286,  # Error-adaptation rate beta
    initialization_std=1e-4,  # Gaussian amplitude width; controls initialize to one
    dt=0.05,  # Fixed forward Euler step; not tuned
    time_metric="ode_time",  # "ode_time" = dt * cumulative updates | "integration_steps"
    stop_mode="budget",  # WPE: "budget" | "fraction"; SK always full budget
    # Fraction mode stops at a qualifying poll, retaining exact first-hit times.
    # Both modes keep solved trajectories evolving; budget mode runs the full cap.
    # Scheduled restarts still apply after success; use None for uninterrupted dynamics.
    stop_fraction=1.0,  # WPE: (0,1]; reported percentile even in budget mode
    stop_check_interval=10,  # Host checks; energy detection is EVERY update
    energy_tolerance=1e-7,  # WPE strict absolute TOTAL-energy excess
    recording_interval=1,  # Snapshots; initialization, attempt boundaries, final state too
    sample_count=1,  # Number of sampled instance trajectories
    instance_ids=None,  # e.g. (0, 3); overrides sample_count
    spin_count=50,  # Sampled amplitudes/spins; integer <= num_nodes or "all"
    control_count=50,  # Controls; integer <= num_nodes or "all"
    recording_seed=2,  # Independent sampling seed for instances and variables
    zoom_fraction=0.1,  # Fraction of executed steps around the solution/best-energy event
    zoom_steps=None,  # Optional (start, end) in cumulative updates
    generate_plots=True,  # CLI: --plots | --no-plots
    show_progress=True,  # CLI: --progress | --no-progress
    progress_interval_seconds=0.1,  # Minimum display refresh interval
    output_root=None,  # Private results/<branch>/cac_study/<date>/<unique-run>/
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
