"""Bounded joint-response quota moves and node-local Resource Rollback."""

from dataclasses import dataclass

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
        return self.base_goodput * self.profile.ratio(quota, self.proportional)


def local_job(state, sia, profiles, sensitivities, job, node, gpus):
    decision = sia.jobs[job]
    key = job, node.id
    old = state.quotas.get(key)
    prop = node.proportional(gpus)
    sensitivity = sensitivities[job].category
    profile = profiles.get(job) if sensitivity != Sensitivity.UNKNOWN else None
    if profile is not None and (not prop.fits(profile.baseline) or not profile.baseline.fits(prop)):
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

    def pair_allocation(self, first, second, capacity):
        if first.locked or second.locked or first.profile is None or second.profile is None:
            return None
        baselines = first.proportional, second.proportional
        base_rates = first.goodput(baselines[0]), second.goodput(baselines[1])
        base = sum(base_rates)
        if base <= EPS:
            return None
        optimal = (first.profile.optimal.maximum(first.floor),
                   second.profile.optimal.maximum(second.floor))
        rates = first.goodput(optimal[0]), second.goodput(optimal[1])
        gain = sum(rates) - base
        if ((optimal[0] + optimal[1]).fits(capacity)
            and all(rate >= before - EPS for rate, before in zip(rates, base_rates))
            and gain / base + EPS >= self.config.min_pair_gain):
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
        if best is None or best[0][0] / base + EPS < self.config.min_pair_gain:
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
        if not self._rollback(index, quotas, capacity, paired, events):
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

        used = total(quotas.values())
        # Release plateaus first, then try bounded joint moves with the resulting slack.
        choices = {j.job: options(j, self.config.local_option_limit) for j in jobs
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
        return quotas, reasons, events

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
