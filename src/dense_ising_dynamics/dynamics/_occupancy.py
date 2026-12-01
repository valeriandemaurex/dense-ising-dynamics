"""Post-hit occupancy totals and exact, unordered successful-state catalogues."""

import torch
import torch.nn.functional as F

CATEGORIES = ("planted_plus", "planted_minus", "other", "out")


def _pack(signs):
    """Positive signs are bits, low bit first; padding bits are zero."""
    bits = F.pad(signs > 0, (0, (-signs.shape[-1]) % 8))
    weights = 2 ** torch.arange(8, device=signs.device, dtype=torch.int64)
    return (bits.reshape(*signs.shape[:-1], -1, 8) * weights).sum(-1).to(torch.uint8)


class _OccupancyRecorder:
    """One configuration; device totals and bounded staging for exceptional states.

    observe classifies endpoints, advance attributes the next interval to the
    previous observation. Only flush/finish synchronize with the host.
    """

    block_size = 128

    def __init__(self, planted):
        self.planted = planted
        b, n = planted.shape
        device = planted.device
        self.steps = torch.zeros((b, 4), device=device, dtype=torch.int64)
        self.time = torch.zeros((b, 4), device=device, dtype=torch.float64)
        self.visited = torch.zeros((b, 2), device=device, dtype=torch.bool)
        self.active = torch.zeros(b, device=device, dtype=torch.bool)
        self.last_parity = torch.full((b,), -1, device=device, dtype=torch.int64)
        self.switches = torch.zeros(b, device=device, dtype=torch.int64)
        self.entry_counts = torch.zeros((b, 3), device=device, dtype=torch.int64)
        self.exit_counts = torch.zeros(b, device=device, dtype=torch.int64)
        self.previous_success = torch.zeros(b, device=device, dtype=torch.bool)
        self.packed = torch.empty(
            (self.block_size, b, (n + 7) // 8), device=device, dtype=torch.uint8
        )
        self.masks = torch.empty((self.block_size, b), device=device, dtype=torch.bool)
        self.durations = torch.empty((self.block_size, b), device=device, dtype=torch.float64)
        self.counts = torch.empty(self.block_size, device=device, dtype=torch.int64)
        self.used = 0
        self.catalogue = {}

    def observe(self, signs, success):
        signs, success = signs[0], success[0]
        plus = success & (signs == self.planted).all(-1)
        minus = success & (signs == -self.planted).all(-1)
        self.category = torch.where(plus, 0, torch.where(minus, 1, torch.where(success, 2, 3)))
        # Count maximal successful episodes, not successful integration steps.
        # The first observed success is an entry, including at initialization.
        entries = success & ~self.previous_success
        self.entry_counts.scatter_add_(
            1, self.category.clamp_max(2)[:, None], entries[:, None].to(torch.int64)
        )
        self.exit_counts.add_((self.previous_success & ~success).to(torch.int64))
        self.previous_success.copy_(success)
        self.active |= success
        self.visited[:, 0] |= plus
        self.visited[:, 1] |= minus
        pair = plus | minus
        self.switches += (pair & (self.last_parity >= 0) & (self.last_parity != self.category)).to(
            torch.int64
        )
        self.last_parity = torch.where(pair, self.category, self.last_parity)
        self.previous_packed = _pack(signs)

    def advance(self, dt):
        duration = dt.to(torch.float64).expand(1, len(self.active))[0]
        self.steps.scatter_add_(1, self.category[:, None], self.active[:, None].to(torch.int64))
        self.time.scatter_add_(1, self.category[:, None], (duration * self.active)[:, None])
        self._stage(duration, 1)

    def _stage(self, duration, count):
        self.packed[self.used].copy_(self.previous_packed)
        self.masks[self.used].copy_(self.active & (self.category == 2))
        self.durations[self.used].copy_(duration)
        self.counts[self.used] = count
        self.used += 1
        if self.used == self.block_size:
            self.flush()

    def flush(self):
        mask = self.masks[: self.used]
        if mask.any().item():
            indices = mask.nonzero()
            packed = self.packed[: self.used][mask].cpu().tolist()
            times = self.durations[: self.used][mask].cpu().tolist()
            counts = self.counts[indices[:, 0]].cpu().tolist()
            instances = indices[:, 1].cpu().tolist()
            for instance, state, count, duration in zip(instances, packed, counts, times):
                key = (instance, bytes(state))
                total = self.catalogue.setdefault(key, [0, 0.0])
                total[0] += count
                total[1] += duration
        self.used = 0

    def finish(self):
        # Final states are visits even though they have no outgoing interval.
        self._stage(torch.zeros_like(self.active, dtype=torch.float64), 0)
        self.flush()
        steps, time, visited = self.steps.cpu(), self.time.cpu(), self.visited.cpu()
        plus, minus = _pack(self.planted).cpu(), _pack(-self.planted).cpu()
        entries = []
        for instance in range(len(steps)):
            for parity, packed in enumerate((plus, minus)):
                if visited[instance, parity]:
                    entries.append(
                        (
                            instance,
                            parity,
                            packed[instance].tolist(),
                            int(steps[instance, parity]),
                            float(time[instance, parity]),
                        )
                    )
        for (instance, packed), (count, duration) in sorted(self.catalogue.items()):
            entries.append((instance, 2, list(packed), count, duration))
        entries.sort(key=lambda row: (row[0], row[1], row[2]))
        return {
            "format_version": 2,
            "categories": list(CATEGORIES),
            "interval_convention": "left_endpoint_after_first_energy_hit",
            "packing": "positive=1; low bit first; zero padding",
            "num_spins": self.planted.shape[-1],
            "planted_spins": self.planted.cpu(),
            "category_steps": steps,
            "category_time": time,
            "visited_parities": visited,
            "parity_switches": self.switches.cpu(),
            "entry_counts": self.entry_counts.cpu(),
            "exit_counts": self.exit_counts.cpu(),
            "state_instance": torch.tensor([e[0] for e in entries], dtype=torch.int64),
            "state_category": torch.tensor([e[1] for e in entries], dtype=torch.int8),
            "state_packed": torch.tensor([e[2] for e in entries], dtype=torch.uint8).reshape(
                len(entries), plus.shape[-1]
            ),
            "state_steps": torch.tensor([e[3] for e in entries], dtype=torch.int64),
            "state_time": torch.tensor([e[4] for e in entries], dtype=torch.float64),
        }
