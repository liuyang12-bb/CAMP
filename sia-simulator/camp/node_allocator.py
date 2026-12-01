"""Bounded joint-response quota moves and node-local Resource Rollback."""

from dataclasses import dataclass
from time import perf_counter

from .model import EPS, ZERO, AllocationError, Resources
from .resource_sensitivity import Sensitivity


@dataclass(frozen=True)
class LocalJob:
    job: str
    proportional: Resources
    floor: Resources
    previous: Resources | None
    locked: bool
    profile: object
    base_goodput: float
    sensitivity: Sensitivity

    def goodput(self, quota):
        if self.profile is None:
            return self.base_goodput
        return self.base_goodput * self.profile.execution_ratio(quota, self.proportional)


def local_job(state, sia, profiles, sensitivities, job, node, gpus):
    decision = sia.jobs[job]
    key = job, node.id
    old = state.quotas.get(key)
    prop = node.proportional(gpus)
    sensitivity = sensitivities[job].category
    profile = profiles.get(job) if sensitivity != Sensitivity.UNKNOWN else None
    if profile is not None and not profile.supports(node, gpus):
        profile = None
    locked = decision.checkpoint and old is not None
    minimum = profile.minimum if profile is not None else old if locked else prop
    usage = state.ram_usage.get(key)
    # An unknown memory footprint cannot justify reducing an existing quota.
    if usage is None:
        usage = old.ram if old is not None else 0
    floor = minimum.maximum(decision.service_floor).maximum(Resources(0, usage))
    if locked:
        if not floor.fits(old):
            raise AllocationError(f"checkpoint quota is below the current floor for {job}")
        floor = old
    return LocalJob(job, prop, floor, old, locked, profile, decision.base_goodput, sensitivity)


def total(quotas):
    return sum(quotas, ZERO)


def options(job, limit):
    if job.locked:
        return (job.floor,)
    baseline = job.proportional.maximum(job.floor)
    if job.profile is None:
        return (baseline,)
    profile = job.profile
    optimal = profile.optimal.maximum(job.floor)
    # Keep endpoints and the axial moves regardless of the size of the grid.
    initial = [optimal, baseline, job.floor,
               Resources(optimal.cpu, baseline.ram), Resources(baseline.cpu, optimal.ram)]
    if job.previous is not None:
        initial.append(job.previous.maximum(job.floor))
    grid = sorted(
        (q for q in profile.response_matrix if job.floor.fits(q)),
        key=lambda q: (-profile.response_matrix[q], q.cpu / max(EPS, baseline.cpu) +
                       q.ram / max(EPS, baseline.ram), q.cpu, q.ram),
    )
    return tuple(dict.fromkeys(initial + grid))[:limit]


class NodeLocalResourceAllocator:
    def __init__(self, config):
        self.config = config
        self.rollback_ms = 0.0
        self.marginal_updates = 0
        self.marginal_checks = 0
        self.peak_marginal_candidates = 0

    def pair_allocation(self, first, second, capacity, *, minimum_gain=None):
        if first.locked or second.locked or first.profile is None or second.profile is None:
            return None
        baselines = first.proportional, second.proportional
        base_rates = first.goodput(baselines[0]), second.goodput(baselines[1])
        base = sum(base_rates)
        if base <= EPS:
            return None
        threshold = self.config.min_pair_gain if minimum_gain is None else minimum_gain
        optimal = (first.profile.optimal.maximum(first.floor),
                   second.profile.optimal.maximum(second.floor))
        rates = first.goodput(optimal[0]), second.goodput(optimal[1])
        gain = sum(rates) - base
        if (minimum_gain is None and (optimal[0] + optimal[1]).fits(capacity)
            and all(rate >= before - EPS for rate, before in zip(rates, base_rates))
            and gain / base + EPS >= threshold):
            return optimal, gain, gain / base

        def scored(job, minimum_goodput):
            rates = ((quota, job.goodput(quota))
                     for quota in options(job, self.config.local_option_limit))
            return tuple((quota, rate) for quota, rate in rates if rate >= minimum_goodput - EPS)

        best = None
        right_options = scored(second, base_rates[1])
        for left, left_rate in scored(first, base_rates[0]):
            for right, right_rate in right_options:
                if not (left + right).fits(capacity):
                    continue
                gain = left_rate + right_rate - base
                score = (gain, -(left.cpu + right.cpu), -(left.ram + right.ram))
                if best is None or score > best[0]:
                    best = score, left, right
        if best is None or best[0][0] / base + EPS < threshold:
            return None
        score, left, right = best
        return (left, right), score[0], score[0] / base

    def proportional(self, jobs, capacity):
        quotas = {
            j.job: j.floor if j.locked else j.proportional
            for j in jobs
        }
        if not total(quotas.values()).fits(capacity) or any(
            not j.floor.fits(quotas[j.job]) for j in jobs
        ):
            raise AllocationError("GPU-proportional quotas violate a minimum, RAM usage, or capacity")
        return quotas

    def allocate(self, jobs, capacity, pairs=(), optimize=True):
        if not optimize:
            return self.proportional(jobs, capacity), {}, []
        index = {j.job: j for j in jobs}
        quotas = {}
        reasons = {}
        events = []
        for j in jobs:
            baseline = j.proportional.maximum(j.floor)
            if j.locked:
                quotas[j.job], reasons[j.job] = j.floor, "checkpoint quota lock"
            elif j.profile is None:
                quotas[j.job], reasons[j.job] = baseline, "unknown or unsupported profile"
            elif j.previous is not None:
                quotas[j.job], reasons[j.job] = j.previous.maximum(j.floor), "existing quota"
            else:
                quotas[j.job], reasons[j.job] = baseline, "proportional starting quota"
        paired = set()
        for pair in pairs:
            quotas.update(zip(pair.jobs, pair.quotas))
            paired.update(pair.jobs)
            reasons.update(dict.fromkeys(pair.jobs, "joint complementary allocation"))
        start = perf_counter()
        feasible = self._rollback(index, quotas, capacity, paired, events)
        self.rollback_ms += (perf_counter() - start) * 1000
        if not feasible:
            # Restore a feasible proportional start before considering lower floors.
            quotas = {j.job: (quotas[j.job] if j.job in paired or j.locked
                              else j.proportional.maximum(j.floor)) for j in jobs}
            events.clear()
            if not total(quotas.values()).fits(capacity):
                quotas = {j.job: j.floor if j.job not in paired else quotas[j.job] for j in jobs}
                if not total(quotas.values()).fits(capacity):
                    raise AllocationError("node resource floors exceed capacity")
                reasons.update({j.job: "capacity-constrained legal floor" for j in jobs
                                if j.job not in paired and not j.locked})
            else:
                reasons.update({j.job: "GPU-proportional recovery after rollback"
                                for j in jobs if j.job not in paired and not j.locked})

        if self.config.local_allocator == "v2":
            self._allocate_marginal(index, quotas, reasons, paired, capacity)
        else:
            self._allocate_v1(index, quotas, reasons, paired, capacity)
        return quotas, reasons, events

    def _allocate_v1(self, index, quotas, reasons, paired, capacity):
        used = total(quotas.values())
        # Release plateaus first, then try bounded joint moves with the resulting slack.
        choices = {j.job: options(j, self.config.local_option_limit) for j in index.values()
                   if j.profile is not None and not j.locked and j.job not in paired}
        for release in (True, False):
            for job, candidates in choices.items():
                j = index[job]
                current = quotas[job]
                available = current if release else capacity - used + current
                feasible = [q for q in (*candidates, current) if q.fits(available)]
                preferred = max(feasible, key=lambda q: self._rank(j, q))
                if preferred != current:
                    used = used - current + preferred
                    quotas[job], reasons[job] = preferred, "bounded joint-response improvement"

    def _allocate_marginal(self, index, quotas, reasons, paired, capacity):
        flexible = {name: item for name, item in sorted(index.items())
                    if item.profile is not None and not item.locked and name not in paired}
        for name, item in flexible.items():
            # Keep the proportional throughput (or the best currently legal starting
            # rate under mandatory floors) while releasing unused resource plateaus.
            current = quotas[name]
            grid = (q for q in item.profile.response_matrix if item.floor.fits(q) and q.fits(current))
            quotas[name] = max((*grid, current), key=lambda q: self._rank(item, q))
            if quotas[name] != current:
                reasons[name] = "joint-response plateau release"

        slack = capacity - total(quotas.values())
        for _ in range(self.config.local_iteration_limit):
            moves = []
            for name, item in flexible.items():
                current = quotas[name]
                rate = item.goodput(current)
                for quota in self._next_moves(item, current, slack):
                    delta = item.goodput(quota) - rate
                    self.marginal_checks += 1
                    if delta <= EPS:
                        continue
                    cost = quota - current
                    units = cost.cpu / max(capacity.cpu, EPS) + cost.ram / max(capacity.ram, EPS)
                    if units > EPS:
                        moves.append((-delta / units, -delta, units, name, quota.cpu, quota.ram))
            self.peak_marginal_candidates = max(self.peak_marginal_candidates, len(moves))
            if not moves:
                break
            _, _, _, name, cpu, ram = min(moves)
            quota = Resources(cpu, ram)
            slack -= quota - quotas[name]
            quotas[name], reasons[name] = quota, "positive marginal joint Goodput"
            self.marginal_updates += 1

    def _next_moves(self, item, current, slack):
        # At most two grid steps per axis, their corresponding joint steps,
        # and the local saturation point. Joint moves cover flat shoulders.
        cpus = [x for x in item.profile.cpu_axis if current.cpu + EPS < x <= current.cpu + slack.cpu + EPS][:2]
        rams = [x for x in item.profile.ram_axis if current.ram + EPS < x <= current.ram + slack.ram + EPS][:2]
        saturation = item.profile.optimal.maximum(current)
        candidates = [Resources(c, current.ram) for c in cpus]
        candidates.extend(Resources(current.cpu, r) for r in rams)
        candidates.extend(Resources(c, r) for c, r in zip(cpus, rams))
        candidates.append(saturation)
        return (q for q in dict.fromkeys(candidates) if q != current and (q - current).fits(slack))

    def _rank(self, job, quota):
        score = job.goodput(quota)
        cpu = quota.cpu / max(job.proportional.cpu, EPS)
        ram = quota.ram / max(job.proportional.ram, EPS)
        return score, -(cpu + ram), -cpu, -ram

    def _rollback(self, jobs, quotas, capacity, protected, events):
        excess = total(quotas.values()) - capacity
        while not excess.fits(ZERO):
            choices = []
            for job, entry in jobs.items():
                if job in protected or entry.locked or entry.profile is None or entry.previous is None:
                    continue
                q = quotas[job]
                floor = entry.floor.maximum(entry.proportional)
                cpu = min(max(0, q.cpu - floor.cpu), max(0, excess.cpu))
                ram = min(max(0, q.ram - floor.ram), max(0, excess.ram))
                for reclaimed in (Resources(cpu, 0), Resources(0, ram), Resources(cpu, ram)):
                    units = reclaimed.cpu / max(capacity.cpu, EPS) + reclaimed.ram / max(capacity.ram, EPS)
                    if units > EPS:
                        new = q - reclaimed
                        loss = max(0, entry.goodput(q) - entry.goodput(new))
                        choices.append((loss / units, job, -units, new, reclaimed, loss))
            if not choices:
                return False
            _, job, _, new, reclaimed, loss = min(choices, key=lambda item: item[:3])
            quotas[job] = new
            excess -= reclaimed
            events.append({"job": job, "reclaimed": reclaimed, "goodput_loss": loss})
        return True
