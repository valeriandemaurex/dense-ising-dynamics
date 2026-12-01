"""Collect every eligible baseline spin flip; no avalanche analysis or plots.

Edit SETTINGS, or use --help for CLI overrides. --dry-run creates no outputs.
"""

from pathlib import Path

from dense_ising_dynamics.activity import RunConfig, parse_args
from dense_ising_dynamics.activity.runner import preview, run

SETTINGS = RunConfig(
    ensemble="wpe",  # "wpe" | "gaussian_sk" (full budget, no energy computation)
    num_nodes=100,
    alpha=1.0,
    batch_size=100,
    num_steps=50_000,
    dtype="float64",  # "float32" | "float64"
    device="auto",  # CUDA when available, otherwise CPU; or explicit "cuda:0"
    instance_seed=0,
    initialization_seed=1,
    chi=0.0,
    kappa=50.0,
    gamma=0.001,  # Paper avalanche recordings
    delta=1.0,
    eta=1.0,
    zeta=0.5,
    rho=0.5,
    integrator="fixed",  # Paper integration; "adaptive" is also available
    dt=0.5,
    h0=0.01,
    nu=0.0,
    epsilon=1e-12,
    dt_min=1e-4,
    dt_max=0.5,
    time_metric="ode_time",  # WPE: "integration_steps" | "ode_time"
    stop_mode="fraction",  # WPE: "fraction" | "budget"; both end each instance at first hit
    stop_fraction=0.99,
    stop_check_interval=10,
    retirement_interval=100,  # WPE only; None retains batch shape, not post-hit events
    energy_tolerance=1e-7,
    burn_in_steps=100,  # Exclude transitions 1..100; first recorded transition ends at 101
    chunk_steps=5000,  # Storage only: detection still occurs EVERY step
    show_progress=True,
    progress_interval_seconds=0.1,
    save_couplings=False,  # --save-couplings: lossless packed instance archive
    output_root=None,  # Private results/<branch>/baseline_activity/<date>/<unique-run>/
    branch_label=None,
    run_name=None,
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
