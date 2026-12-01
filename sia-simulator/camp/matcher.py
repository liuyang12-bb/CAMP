"""Deterministic bounded greedy matching by signed CPU/RAM demand."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain, islice
from time import perf_counter

from .model import EPS, NodeId, Resources, frozen
from .node_allocator import local_job, total
from .resource_sensitivity import Sensitivity


@dataclass(frozen=True)
class ComplementaryPair:
    jobs: tuple[str, str]
    node: NodeId
    quotas: tuple[Resources, Resources]
    score: float
    gain: float
    relative_gain: float


@dataclass(frozen=True)
class PairingDiagnostics:
    candidate_checks: int
    eligible_jobs: int
    success_rate: float
    elapsed_ms: float
    unmatched_reasons: dict[str, str]


@dataclass(frozen=True)
class PairingResult:
    pairs: tuple[ComplementaryPair, ...]
    diagnostics: PairingDiagnostics


class ResourceComplementaryMatcher:
    def __init__(self, state, sia, profiles, sensitivities, placer, allocator, config):
        self.state, self.sia = state, sia
        self.profiles, self.sensitivities = profiles, sensitivities
        self.placer, self.allocator, self.config = placer, allocator, config
        self.reservations = {}

    def _bucket(self, demand):
        t = self.config.demand_tolerance
        return tuple(1 if x > t else -1 if x < -t else 0
                     for x in (demand.cpu, demand.ram))

    def _entry(self, job, node):
        gpus = self.placer.placements[job].count(node)
        if not gpus:
            gpus = self.sia.jobs[job].config.gpu_count
        return local_job(self.state, self.sia, self.profiles, self.sensitivities,
                         job, self.state.nodes[node], gpus)

    def _reserved(self, job, node):
        if (job, node) in self.reservations:
            return self.reservations[job, node]
        entry = self._entry(job, node)
        return entry.floor if entry.locked else entry.proportional.maximum(entry.floor)

    def _score(self, left, right):
        a, b = (self.profiles[job] for job in (left, right))
        first, second = a.optimal - a.baseline, b.optimal - b.baseline
        combined = (a.optimal + b.optimal) - (a.baseline + b.baseline)
        base = a.baseline + b.baseline
        return sum(
            (abs(x) + abs(y) - abs(z)) / max(reference, EPS)
            for x, y, z, reference in (
                (first.cpu, second.cpu, combined.cpu, base.cpu),
                (first.ram, second.ram, combined.ram, base.ram),
            )
        )

    def _trial(self, left, right):
        if all(self.sensitivities[j].category == Sensitivity.INSENSITIVE for j in (left, right)):
            return None, "pair needs a sensitive job"
        score = self._score(left, right)
        if score <= EPS:
            return None, "no opposing resource demand"
        explored = False
        for node, others in self.placer.pair_nodes(left, right):
            a, b = self._entry(left, node), self._entry(right, node)
            # A pair cannot fund its uplift by reducing a third job's proportional quota.
            used = total(self._reserved(j, node) for j in sorted(others))
            capacity = self.state.nodes[node].capacity - used
            if not (a.floor + b.floor).fits(capacity):
                continue
            explored = True
            result = self.allocator.pair_allocation(a, b, capacity)
            if result is not None:
                quotas, gain, relative = result
                return ComplementaryPair((left, right), node, quotas, score, gain, relative), ""
            # The first GPU- and floor-feasible node defines the local quota trial.
            break
        return None, ("joint Goodput below threshold" if explored else
                      "no compatible node with spare GPU and legal CPU/RAM")

    def match(self, enabled=True):
        start = perf_counter()
        buckets = defaultdict(lambda: defaultdict(dict))
        group = {}
        reasons = {}
        for job in sorted(self.sia.jobs):
            item = self.sia.jobs[job]
            old = self.state.previous.get(job, ())
            if not enabled:
                reasons[job] = "matching disabled"
            elif item.logical_nodes != 1 or item.scale_unit != 1 or item.checkpoint:
                reasons[job] = "multi-node, scale unit, or checkpoint exclusion"
            elif old and job not in self.placer.pinned:
                reasons[job] = "Sia GPU configuration changed this round"
            elif self.sensitivities[job].category == Sensitivity.UNKNOWN:
                reasons[job] = self.sensitivities[job].reason
            else:
                demand = self._bucket(self.sensitivities[job].demand)
                group[job] = item.config.gpu_type, demand
                buckets[item.config.gpu_type][demand][job] = None
        pairs, matched = [], set()
        checks = 0
        order = sorted(group, key=lambda j: (j not in self.placer.pinned, j))
        for left in order:
            if left in matched:
                continue
            gpu, demand = group[left]
            by_demand = buckets[gpu]
            del by_demand[demand][left]
            compatible = sorted(
                ((sum(a * b < 0 for a, b in zip(demand, k)), k) for k in by_demand),
                reverse=True,
            )
            candidates = islice(chain.from_iterable(by_demand[k] for n, k in compatible if n),
                                self.config.candidate_limit)
            valid = []
            failures = set()
            for right in candidates:
                checks += 1
                pair, reason = self._trial(left, right)
                if pair:
                    valid.append(pair)
                else:
                    failures.add(reason)
            if not valid:
                reasons[left] = ", ".join(sorted(failures)) or "no eligible complementary candidate"
                continue
            pair = min(valid, key=lambda p: (-p.score, -p.relative_gain, p.jobs[1]))
            pairs.append(pair)
            matched.update(pair.jobs)
            del by_demand[group[pair.jobs[1]][1]][pair.jobs[1]]
            self.placer.place_pair(*pair.jobs, pair.node)
            self.reservations.update({(j, pair.node): q for j, q in zip(pair.jobs, pair.quotas)})
        diagnostics = PairingDiagnostics(checks, len(group), len(matched) / max(1, len(group)),
                                         (perf_counter() - start) * 1000, frozen(reasons))
        return PairingResult(tuple(pairs), diagnostics)
