"""Terminal/Colab text rendering for compact search progress notifications."""

from contextlib import contextmanager

from tqdm import tqdm

from ..dynamics import SearchProgress


@contextmanager
def progress_display(config, num_spins, budget):
    """Yield a search callback, or None; always close the bar on exit."""
    if not config.show_progress:
        yield None
        return

    wpe = config.ensemble == "wpe"
    # The rate counts batch integration steps, never instances or ODE time.
    # No solution ETA: the budget is only an upper bound on WPE work.
    bar_format = "{desc}: {n_fmt}/{total_fmt} steps |{bar}| [{elapsed}, {rate_noinv_fmt}] {postfix}"
    bar = tqdm(
        total=budget,
        desc=f"N={num_spins} {'WPE' if wpe else 'SK'}",
        unit="steps",
        dynamic_ncols=True,
        mininterval=0,
        miniters=1,
        bar_format=bar_format,
        postfix="initializing",
    )
    last_text = "initializing"
    last_status = None

    def update(progress: SearchProgress):
        nonlocal last_text, last_status
        parts = []
        if wpe:
            label = (
                "observed solved"
                if getattr(config, "evaluation_mode", "pooled_any_member") == "pooled_any_member"
                else "max within one config"
            )
            parts.append(f"{label}={progress.observed_solved}/{progress.total_instances}")
            if progress.required_solved is not None:
                parts.append(f"target={progress.required_solved}")
        parts.append(progress.status.replace("_", " "))
        if progress.ode_pending:
            parts.append("checking ODE coverage")
        last_text = "; ".join(parts)
        last_status = progress.status
        bar.set_postfix_str(last_text, refresh=False)
        delta = progress.step - bar.n
        if delta:
            bar.update(delta)
        else:
            bar.refresh()

    try:
        yield update
    except BaseException as error:
        if last_status != "numerical_failure":
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "error"
            bar.set_postfix_str(f"{status}; last report: {last_text}")
        raise
    finally:
        bar.close()
