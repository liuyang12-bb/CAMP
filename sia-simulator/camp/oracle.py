"""Exact small-node oracle on the supplied discrete quota points."""

from .model import EPS, Resources


def discrete_oracle(jobs, capacity, *, preserve_proportional=False, realized=None):
    """Return maximum total Goodput over a fixed physical placement.

    Dynamic programming merges partial assignments with the same CPU/RAM sum.
    Each job chooses one measured grid point, its proportional point, or its floor.
    Optionally include feasible realized quotas and require proportional Goodput.
    """
    states = {Resources(0, 0): 0.0}
    for job in jobs:
        if job.locked:
            candidates = {job.floor}
        elif job.profile is None:
            candidates = {job.proportional.maximum(job.floor)}
        else:
            candidates = {job.proportional, job.floor, *job.profile.response_matrix}
        if realized is not None and job.job in realized:
            candidates.add(realized[job.job])
        options = [(quota, job.goodput(quota)) for quota in candidates
                   if job.floor.fits(quota) and quota.fits(capacity)]
        if preserve_proportional:
            minimum_goodput = job.goodput(job.proportional)
            options = [(q, rate) for q, rate in options if rate >= minimum_goodput - EPS]
        # Eliminate dominated allocations without changing the discrete optimum.
        options.sort(key=lambda item: (item[0].cpu, item[0].ram))
        frontier = []
        for quota, rate in options:
            if not any(other.fits(quota) and value >= rate for other, value in frontier):
                frontier.append((quota, rate))
        next_states = {}
        for used, total in states.items():
            for quota, goodput in frontier:
                combined = used + quota
                if combined.fits(capacity):
                    next_states[combined] = max(next_states.get(combined, 0), total + goodput)
        states = next_states
    if not states:
        raise ValueError("no feasible allocation on the oracle grid")
    return max(states.values())
