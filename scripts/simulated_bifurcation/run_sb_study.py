"""Study one dSB configuration and its sampled restart trajectories.

Edit SETTINGS below, or use --help for CLI overrides.
Use --dry-run to inspect the resolved setup without creating outputs.
"""

from pathlib import Path

from dense_ising_dynamics.simulated_bifurcation.config import StudyConfig, parse_args
from dense_ising_dynamics.simulated_bifurcation.workflows import preview, run

# Parameters selected for the paper's WPE comparison; one full anneal by default.
SETTINGS = StudyConfig(
    ensemble="wpe",  # "wpe" | "gaussian_sk"
    num_nodes=100,
    alpha=1.0,  # WPE only
    batch_size=100,
    num_steps=32_000,  # One full anneal; increase to observe repeated attempts
    restart_interval=32_000,  # Anneal updates per attempt; None ramps over the full budget
    dtype="float64",  # "float64" | "float32"
    device="auto",  # CUDA if available, otherwise CPU; or explicit "cpu" / "cuda:0"
    instance_seed=0,
    initialization_seed=1,  # Independent uniform [-0.1,0.1] positions and momenta
    coupling_gain=1.4337659459666796,  # Selected at N=200, alpha=1; g/(J_rms*sqrt(N))
    dt=0.5,  # Fixed kick/drift step used in the paper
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
    spin_count=50,  # Sampled positions/spins; integer <= num_nodes or "all"
    momentum_count=50,  # Momenta; integer <= num_nodes or "all"
    recording_seed=2,  # Independent sampling seed for instances and variables
    zoom_fraction=0.1,  # Fraction of executed steps around the solution/best-energy event
    zoom_steps=None,  # Optional (start, end) in cumulative updates
    generate_plots=True,  # CLI: --plots | --no-plots
    show_progress=True,  # CLI: --progress | --no-progress
    progress_interval_seconds=0.1,  # Minimum display refresh interval
    output_root=None,  # Private results/<branch>/sb_study/<date>/<unique-run>/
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
