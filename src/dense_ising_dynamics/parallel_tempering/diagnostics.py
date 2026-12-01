"""On-device acceptance/transport counters and selected CPU histories."""

from dataclasses import dataclass

import torch

from ..dynamics._model import _integer


@dataclass(frozen=True)
class Recording:
    """Instance IDs are explicit and do not consume the solver's random stream."""

    interval: int = 1
    instance_ids: tuple[int, ...] = (0,)
    burn_in_steps: int = 0
    store_history: bool = True

    def validate(self, batch, budget):
        if not isinstance(self.store_history, bool):
            raise TypeError("store_history must be boolean.")
        _integer("recording interval", self.interval, 1)
        _integer("burn_in_steps", self.burn_in_steps, 0)
        if self.burn_in_steps > budget:
            raise ValueError("burn_in_steps must not exceed the budget.")
        if not isinstance(self.instance_ids, (tuple, list)):
            raise TypeError("instance_ids must be an explicit sequence.")
        for index in self.instance_ids:
            _integer("instance ID", index, 0)
            if index >= batch:
                raise ValueError("instance ID is outside the batch.")
        if len(set(self.instance_ids)) != len(self.instance_ids):
            raise ValueError("instance IDs must be unique.")


def _ratio(numerator, denominator):
    return torch.where(denominator > 0, numerator.double() / denominator.clamp(min=1), torch.nan)


class _Window:
    def __init__(self, b, n, r, budget, device, start):
        self.start, self.n = start, n
        opts = {"device": device, "dtype": torch.int64}
        self.local_accepted = torch.zeros((b, r), **opts)
        self.local_attempted = torch.zeros_like(self.local_accepted)
        self.swap_accepted = torch.zeros((b, r - 1), **opts)
        self.swap_attempted = torch.zeros_like(self.swap_accepted)
        self.cold_count = torch.zeros_like(self.local_accepted)
        self.labelled_count = torch.zeros_like(self.local_accepted)
        self.labels = torch.full((b, r), -1, device=device, dtype=torch.int8)
        self.trip_start = torch.full((b, r), -1, **opts)
        self.seen_hot = torch.zeros((b, r), device=device, dtype=torch.bool)
        self.trip_count = torch.zeros_like(self.local_accepted)
        self.trip_sum = torch.zeros_like(self.local_accepted)
        self.trip_min = torch.full((b, r), torch.iinfo(torch.int64).max, **opts)
        self.trip_max = torch.zeros_like(self.local_accepted)
        # Powers-of-two bins represent completed durations, not unfinished trips.
        bins = max(1, max(budget, 1).bit_length())
        self.trip_edges = 2 ** torch.arange(bins + 1, device=device, dtype=torch.float64)
        self.trip_histogram = torch.zeros((b, bins), **opts)
        self.walkers = torch.arange(r, device=device)[None, :]
        self.energy_samples = 0
        self.energy_mean = torch.zeros((b, r), device=device, dtype=torch.float64)
        self.energy_m2 = torch.zeros_like(self.energy_mean)

    def initialize(self, slots):
        self.labels.scatter_(1, slots[:, :1], 1)
        self.labels.scatter_(1, slots[:, -1:], 0)
        self.trip_start.scatter_(1, slots[:, :1], self.start)

    def local(self, accepted):
        self.local_accepted += accepted
        self.local_attempted += self.n

    def energy(self, values):
        self.energy_samples += 1
        delta = values - self.energy_mean
        self.energy_mean += delta / self.energy_samples
        self.energy_m2 += delta * (values - self.energy_mean)

    def exchange(self, step, left, accepted, slots):
        self.swap_accepted.index_add_(1, left, accepted.to(torch.int64))
        self.swap_attempted[:, left] += 1
        cold = self.walkers == slots[:, :1]
        hot = self.walkers == slots[:, -1:]
        completed = cold & self.seen_hot & (self.trip_start >= 0)
        duration = step - self.trip_start
        self.trip_count += completed
        self.trip_sum += torch.where(completed, duration, 0)
        self.trip_min = torch.where(
            completed, torch.minimum(self.trip_min, duration), self.trip_min
        )
        self.trip_max = torch.where(
            completed, torch.maximum(self.trip_max, duration), self.trip_max
        )
        indices = torch.bucketize(duration.double(), self.trip_edges[1:], right=True)
        self.trip_histogram.scatter_add_(
            1, indices.clamp(max=self.trip_histogram.shape[1] - 1), completed.to(torch.int64)
        )
        self.trip_start = torch.where(
            cold & ((self.trip_start < 0) | completed), step, self.trip_start
        )
        self.seen_hot = (self.seen_hot | (hot & (self.trip_start >= 0))) & ~cold
        self.labels = torch.where(cold, 1, torch.where(hot, 0, self.labels)).to(torch.int8)
        labels_at_t = self.labels.gather(1, slots)
        self.cold_count += labels_at_t == 1
        self.labelled_count += labels_at_t >= 0

    def counts(self):
        return {
            name: getattr(self, name)
            for name in (
                "local_accepted",
                "local_attempted",
                "swap_accepted",
                "swap_attempted",
                "cold_count",
                "labelled_count",
                "trip_count",
                "trip_sum",
            )
        }

    def summary(self, end):
        counts = self.counts()
        aggregate = {name: value.sum(dim=0) for name, value in counts.items()}
        total_trips = self.trip_count.sum()
        unfinished = (self.trip_start >= 0) & (self.trip_start < end)
        flow = _ratio(self.cold_count, self.labelled_count)
        return {
            "start_step": self.start,
            "end_step": end,
            "per_instance": counts
            | {
                "flow": flow,
                "swap_acceptance": _ratio(self.swap_accepted, self.swap_attempted),
                "round_trip_min_steps": torch.where(self.trip_count > 0, self.trip_min, -1),
                "round_trip_max_steps": torch.where(self.trip_count > 0, self.trip_max, -1),
                "round_trip_histogram": self.trip_histogram,
                "unfinished_trip_count": unfinished.sum(dim=1),
                "energy_mean": self.energy_mean
                if self.energy_samples
                else self.energy_mean + torch.nan,
                "energy_variance": self.energy_m2 / max(1, self.energy_samples)
                if self.energy_samples
                else self.energy_m2 + torch.nan,
            },
            "aggregate": aggregate
            | {
                "local_acceptance": _ratio(
                    aggregate["local_accepted"], aggregate["local_attempted"]
                ),
                "swap_acceptance": _ratio(aggregate["swap_accepted"], aggregate["swap_attempted"]),
                "flow": _ratio(aggregate["cold_count"], aggregate["labelled_count"]),
                # Missing coverage stays NaN: never silently omit difficult instances.
                "mean_instance_flow": flow.mean(dim=0),
                "flow_coverage_fraction": (self.labelled_count > 0).double().mean(),
                "zero_trip_instance_fraction": (self.trip_count.sum(dim=1) == 0).double().mean(),
                "round_trip_rate_per_instance_step": _ratio(
                    total_trips,
                    torch.full_like(total_trips, self.trip_count.shape[0] * (end - self.start)),
                ),
                "round_trip_count": total_trips,
                "round_trip_mean_steps": _ratio(self.trip_sum.sum(), total_trips),
                "round_trip_min_steps": torch.where(total_trips > 0, self.trip_min.min(), -1),
                "round_trip_max_steps": torch.where(total_trips > 0, self.trip_max.max(), -1),
                "round_trip_histogram": self.trip_histogram.sum(dim=0),
                "round_trip_bin_edges_steps": self.trip_edges,
                "unfinished_trip_count": unfinished.sum(),
                "energy_samples_per_instance": self.energy_samples,
                "energy_mean": self.energy_mean.mean(dim=0)
                if self.energy_samples
                else self.energy_mean[0] + torch.nan,
                "energy_std": (
                    self.energy_m2.mean(dim=0) / max(1, self.energy_samples)
                    + self.energy_mean.var(dim=0, correction=0)
                ).sqrt()
                if self.energy_samples
                else self.energy_mean[0] + torch.nan,
            },
        }


class Recorder:
    def __init__(self, config, b, n, r, budget, device):
        self.config = config
        self.ids = torch.tensor(config.instance_ids, device=device, dtype=torch.int64)
        self.windows = [
            _Window(b, n, r, budget, device, 0),
            _Window(b, n, r, budget, device, config.burn_in_steps),
        ]
        self.snapshots = []
        self.last_step = None

    def initialize(self, slots):
        self.windows[0].initialize(slots)
        if self.config.burn_in_steps == 0:
            self.windows[1].initialize(slots)

    def local(self, step, accepted):
        for window in self.windows:
            if step > window.start:
                window.local(accepted)

    def exchange(self, step, left, accepted, slots):
        for window in self.windows:
            if step > window.start:
                window.exchange(step, left, accepted, slots)

    def boundary(self, step, slots, energy):
        at_t = energy.gather(1, slots)
        for window in self.windows:
            if step > window.start:
                window.energy(at_t)
        if step == self.config.burn_in_steps:
            self.windows[1].initialize(slots)

    def capture(self, step, energy, slots, positions, best_energy, hit_step):
        if not self.config.store_history:
            return
        if step == self.last_step:
            return
        self.last_step = step
        at_t = energy.gather(1, slots)
        row = {
            "steps": torch.tensor(step, device="cpu", dtype=torch.int64),
            "energy": at_t.index_select(0, self.ids).detach().cpu(),
            "walker_temperature_indices": positions.index_select(0, self.ids).detach().cpu(),
            "mean_energy": at_t.mean(dim=0).detach().cpu(),
            "energy_std": at_t.std(dim=0, correction=0).detach().cpu(),
            "mean_best_energy": best_energy.mean().detach().cpu(),
            "selected_best_energy": best_energy.index_select(0, self.ids).detach().cpu(),
        }
        if hit_step is not None:
            row["solved_fraction"] = (hit_step >= 0).double().mean().detach().cpu()
        for name, value in self.windows[0].counts().items():
            row[name] = value.sum(dim=0).detach().cpu()
        self.snapshots.append(row)

    def history(self):
        if not self.config.store_history:
            return None
        return {
            name: torch.stack([row[name] for row in self.snapshots]) for name in self.snapshots[0]
        } | {"instance_ids": self.ids.cpu()}

    def summaries(self, end):
        return {
            "whole_run": self.windows[0].summary(end),
            "post_burn_in": self.windows[1].summary(end)
            if end > self.config.burn_in_steps
            else None,
            "burn_in_steps": self.config.burn_in_steps,
        }
