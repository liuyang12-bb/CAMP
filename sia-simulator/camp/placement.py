"""Stable placement over the original Sia placement proposal."""

from collections import defaultdict
from itertools import chain, repeat

from .model import AllocationError, PlacementResult, counts, frozen


def unchanged(decision, old):
    return bool(old) and len(old) == decision.config.gpu_count and old[0][0] == decision.config.gpu_type


def shape(decision, node_gpus):
    full, tail = divmod(decision.config.gpu_count, node_gpus)
    return (node_gpus,) * full + ((tail,) if tail else ())


class ResourceAwarePlacer:
    def __init__(self, state, sia, stable=True):
        self.state, self.sia = state, sia
        self.remaining = {node: item.gpus for node, item in state.nodes.items()}
        self.placements = {}
        self.residents = defaultdict(set)
        self.reasons = {}
        self.pinned = {
            job for job, decision in sia.jobs.items()
            if unchanged(decision, state.previous.get(job, ())) and stable
        }
        self.groups = defaultdict(list)
        for node in sorted(state.nodes):
            self.groups[node[0]].append(node)
        if not stable:
            for job, proposed in sia.native.items():
                self._place(job, proposed, "Sia native placement")
            return
        for job in sorted(self.pinned):
            old = state.previous[job]
            if not self._legal_shape(job, old) or not self._fits(old):
                raise AllocationError(f"cannot retain running placement of {job}")
            self._place(job, old, "retained running placement")

        remaining_jobs = [job for job in sia.native if job not in self.pinned]
        if all(self._legal_shape(job, sia.native[job]) for job in remaining_jobs):
            aggregate = counts(chain.from_iterable(sia.native[job] for job in remaining_jobs))
            if all(n <= self.remaining[node] for node, n in aggregate.items()):
                for job in remaining_jobs:
                    self._place(job, sia.native[job], "Sia native placement")
                return
        # Native placement may conflict with pinned jobs. Keep Sia's largest-first,
        # full-node-first policy, with native node IDs first where they still fit.
        order = sorted(remaining_jobs, key=lambda job: -sia.jobs[job].config.gpu_count)
        for job in order:
            placement = sia.native[job]
            if self._legal_shape(job, placement) and self._fits(placement):
                self._place(job, placement, "Sia native placement")
            else:
                self._repair(job)

    def _legal_shape(self, job, placement):
        decision = self.sia.jobs[job]
        group = self.groups[decision.config.gpu_type]
        return sorted(counts(placement).values()) == sorted(
            shape(decision, self.state.nodes[group[0]].gpus))

    def _fits(self, placement):
        return all(n <= self.remaining[node] for node, n in counts(placement).items())

    def _place(self, job, placement, reason):
        self.placements[job] = tuple(placement)
        self.reasons[job] = reason
        for node, n in counts(placement).items():
            self.remaining[node] -= n
            self.residents[node].add(job)

    def _repair(self, job):
        decision = self.sia.jobs[job]
        group = self.groups[decision.config.gpu_type]
        native_order = dict.fromkeys(self.sia.native[job])
        ordered = list(reversed(group)) if self.sia.smart else group
        ordered = tuple(dict.fromkeys(chain(native_order, ordered)))
        selected = {}
        for gpus in shape(decision, self.state.nodes[group[0]].gpus):
            eligible = [n for n in ordered if n not in selected and self.remaining[n] >= gpus]
            if not eligible:
                raise AllocationError(f"Sia configuration of {job} conflicts with stable placement")
            if self.sia.smart:
                eligible.sort(key=lambda n: self.remaining[n])
            selected[eligible[0]] = gpus
        self._place(job, tuple(chain.from_iterable(repeat(n, g) for n, g in selected.items())),
                    "Sia packing order with running placements reserved")

    def pair_nodes(self, left, right):
        jobs = (left, right)
        decision = self.sia.jobs[left]
        group = self.groups[decision.config.gpu_type]
        pinned = {self.placements[j][0] for j in jobs if j in self.pinned}
        if len(pinned) > 1:
            return
        need = sum(self.sia.jobs[j].config.gpu_count for j in jobs)
        preferred = (self.placements[left][0], self.placements[right][0])
        order = list(pinned) if pinned else list(dict.fromkeys(chain(preferred, group)))

        def spare(node):
            return self.remaining[node] + sum(
                self.sia.jobs[j].config.gpu_count for j in jobs if self.placements[j][0] == node)

        if self.sia.smart:
            order.sort(key=spare)
        for node in order:
            if need <= spare(node):
                yield node, self.residents[node] - set(jobs)

    def place_pair(self, left, right, node):
        for job in (left, right):
            old = self.placements[job]
            self.remaining[old[0]] += len(old)
            self.residents[old[0]].remove(job)
            self._place(job, (node,) * len(old), f"complementary unit on {node}")

    def result(self):
        return PlacementResult(frozen(self.placements), frozen(self.reasons))
