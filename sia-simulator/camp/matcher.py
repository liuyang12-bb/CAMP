"""Deterministic bounded greedy matching by signed CPU/RAM demand."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import chain, islice
from time import perf_counter

from .model import AllocationError, EPS, NodeId, Resources, frozen
from .node_allocator import NodeLocalResourceAllocator, local_job, total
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
    node_checks: int = 0
    candidate_generation_ms: float = 0.0
    node_checks_ms: float = 0.0
    node_trials: tuple[dict, ...] = ()
    jobs_with_partner: int = 0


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
        self.node_checks = 0
        self.node_checks_ms = 0.0
        self.node_trials = []
        self.accepted_by_node = defaultdict(list)
        self.preview_allocator = NodeLocalResourceAllocator(config)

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
        first, second = (self.sensitivities[job].delta for job in (left, right))
        combined = first + second
        base = a.optimal + b.optimal - combined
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
        if self.config.pairing_version == "v1":
            return self._legacy_trial(left, right, score)

        reasons = set()
        candidates = islice(self.placer.pair_nodes(left, right), self.config.candidate_node_limit)
        for node, others in candidates:
            start = perf_counter()
            self.node_checks += 1
            offer, audit = self._evaluate_node(left, right, node, others, score)
            self.node_checks_ms += (perf_counter() - start) * 1000
            self.node_trials.append(audit)
            if offer is not None:
                return offer, ""
            reasons.add(audit["rejection_reason"])
        return None, ", ".join(sorted(reasons)) or "no compatible GPU node within current placement"

    def _legacy_trial(self, left, right, score):
        explored = False
        for node, others in self.placer.pair_nodes(left, right):
            start = perf_counter()
            self.node_checks += 1
            a, b = self._entry(left, node), self._entry(right, node)
            # A pair cannot fund its uplift by reducing a third job's proportional quota.
            used = total(self._reserved(j, node) for j in sorted(others))
            capacity = self.state.nodes[node].capacity - used
            if not (a.floor + b.floor).fits(capacity):
                self.node_checks_ms += (perf_counter() - start) * 1000
                continue
            explored = True
            result = self.allocator.pair_allocation(a, b, capacity)
            self.node_checks_ms += (perf_counter() - start) * 1000
            if result is not None:
                quotas, gain, relative = result
                return ComplementaryPair((left, right), node, quotas, score, gain, relative), ""
            break
        return None, ("joint Goodput below threshold" if explored else
                      "no compatible node with spare GPU and legal CPU/RAM")

    def _evaluate_node(self, left, right, node, others, score):
        jobs = left, right
        a, b = self._entry(left, node), self._entry(right, node)
        audit = {
            "job_a": left, "job_b": right, "candidate_node": node,
            "complementarity_score": score,
            "pair_goodput_before": a.goodput(a.proportional) + b.goodput(b.proportional),
            "pair_goodput_after": None, "pair_gain": None, "pair_relative_gain": None,
            "node_goodput_before": None, "node_goodput_after": None,
            "other_jobs_goodput_change": {}, "other_jobs_quota_change": {},
            "pair_quota_offer": None, "affected_nodes": [], "feasibility": False,
            "rejection_reason": "", "selected": False,
        }
        capacity = self.state.nodes[node].capacity
        protected = total(self._reserved(job, node) for job in sorted(others))
        audit["protected_resources"] = asdict(protected)
        audit["pair_resource_budget"] = asdict(capacity - protected)
        if not (a.floor + b.floor).fits(capacity - protected):
            audit["rejection_reason"] = "node CPU/RAM floors and protected quotas exceed capacity"
            return None, audit
        result = self.allocator.pair_allocation(a, b, capacity - protected, minimum_gain=0)
        if result is None:
            audit["rejection_reason"] = "no pair quota preserves both proportional rates"
            return None, audit
        quotas, gain, relative = result
        offer = ComplementaryPair(jobs, node, quotas, score, gain, relative)
        audit.update(pair_goodput_after=audit["pair_goodput_before"] + gain,
                     pair_gain=gain, pair_relative_gain=relative,
                     pair_quota_offer=[asdict(q) for q in quotas])
        if gain <= EPS or relative + EPS < self.config.min_pair_gain:
            audit["rejection_reason"] = "joint Goodput below threshold"
            return None, audit
        try:
            self._audit_neighborhood(offer, audit)
        except AllocationError as error:
            audit["rejection_reason"] = str(error)
            return None, audit
        audit["feasibility"] = True
        return offer, audit

    def _audit_neighborhood(self, offer, audit):
        moved = set(offer.jobs)
        destination = offer.node
        affected = {destination, *(self.placer.placements[j][0] for j in moved)}
        changes = {}
        quota_changes = {}
        below_protected = []
        old_pair_rates, new_pair_rates = {}, {}
        shared_response = any(self.profiles[j].uses_node_reference for j in moved)
        for node in sorted(affected):
            before_jobs = self.placer.residents[node]
            after_jobs = (before_jobs - moved) | (moved if node == destination else set())
            committed = tuple(self.accepted_by_node[node])
            after_pairs = (*committed, offer) if node == destination else committed
            old_rates, old_quotas = self._node_snapshot(node, before_jobs, committed)
            new_rates, new_quotas = self._node_snapshot(node, after_jobs, after_pairs)
            old_pair_rates.update({j: old_rates[j] for j in before_jobs & moved})
            new_pair_rates.update({j: new_rates[j] for j in after_jobs & moved})
            for job in sorted((before_jobs & after_jobs) - moved):
                entry = self._entry(job, node)
                # A checkpoint may already be running below its prospective
                # proportional quota. The pairing must preserve its committed rate.
                floor = (old_rates[job] if entry.locked or shared_response
                         else entry.goodput(entry.proportional))
                if new_rates[job] + EPS < floor:
                    below_protected.append(job)
                changes[job] = new_rates[job] - old_rates[job]
                if new_quotas[job] != old_quotas[job]:
                    quota_changes[job] = {"node": node, "before": asdict(old_quotas[job]),
                                          "after": asdict(new_quotas[job])}
            before, after = sum(old_rates.values()), sum(new_rates.values())
            audit["affected_nodes"].append({"node": node, "before": before, "after": after})
            if node == destination:
                audit.update(node_goodput_before=before, node_goodput_after=after)
        audit["other_jobs_goodput_change"] = changes
        audit["other_jobs_quota_change"] = quota_changes
        audit["pair_penalty_from_current_placement"] = {
            j: new_pair_rates[j] - old_pair_rates[j] for j in offer.jobs}
        audit["affected_goodput_before"] = sum(n["before"] for n in audit["affected_nodes"])
        audit["affected_goodput_after"] = sum(n["after"] for n in audit["affected_nodes"])
        if below_protected:
            raise AllocationError(f"residents would fall below protected Goodput: {below_protected}")
        if shared_response and any(new_pair_rates[j] + EPS < old_pair_rates[j] for j in offer.jobs):
            raise AllocationError("pair member would fall below its current optimized Goodput")
        if (audit["node_goodput_after"] + EPS < audit["node_goodput_before"]
                or audit["affected_goodput_after"] + EPS < audit["affected_goodput_before"]):
            raise AllocationError("node or affected-node Aggregate Goodput would decrease")

    def _node_snapshot(self, node, jobs, pairs):
        items = [self._entry(job, node) for job in sorted(jobs)]
        quotas, _, _ = self.preview_allocator.allocate(items, self.state.nodes[node].capacity, pairs)
        return {item.job: item.goodput(quotas[item.job]) for item in items}, quotas

    def match(self, enabled=True):
        start = perf_counter()
        generation_start = perf_counter()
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
        jobs_with_partner = set()
        order = sorted(group, key=lambda j: (j not in self.placer.pinned, j))
        generation_ms = (perf_counter() - generation_start) * 1000
        for left in order:
            if left in matched:
                continue
            gpu, demand = group[left]
            generation_start = perf_counter()
            by_demand = buckets[gpu]
            del by_demand[demand][left]
            compatible = sorted(
                ((sum(a * b < 0 for a, b in zip(demand, k)), k) for k in by_demand),
                reverse=True,
            )
            candidates = list(islice(chain.from_iterable(by_demand[k] for n, k in compatible if n),
                                     self.config.candidate_limit))
            if candidates:
                jobs_with_partner.add(left)
                jobs_with_partner.update(candidates)
            generation_ms += (perf_counter() - generation_start) * 1000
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
            if self.config.pairing_version == "v1":
                rank = lambda p: (-p.score, -p.relative_gain, p.jobs[1])
            else:
                rank = lambda p: (-p.gain, -p.score, p.jobs[1])
            pair = min(valid, key=rank)
            pairs.append(pair)
            matched.update(pair.jobs)
            del by_demand[group[pair.jobs[1]][1]][pair.jobs[1]]
            self.placer.place_pair(*pair.jobs, pair.node)
            self.accepted_by_node[pair.node].append(pair)
            for trial in reversed(self.node_trials):
                if trial["job_a"] != left:
                    break
                if trial["job_b"] == pair.jobs[1] and trial["candidate_node"] == pair.node:
                    trial["selected"] = True
                    break
            self.reservations.update({(j, pair.node): q for j, q in zip(pair.jobs, pair.quotas)})
        diagnostics = PairingDiagnostics(checks, len(group), len(matched) / max(1, len(group)),
                                         (perf_counter() - start) * 1000, frozen(reasons),
                                         self.node_checks, generation_ms, self.node_checks_ms,
                                         tuple(self.node_trials), len(jobs_with_partner))
        return PairingResult(tuple(pairs), diagnostics)
