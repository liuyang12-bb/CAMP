"""CAMP's round-level scheduler, independent of the Sia simulator classes."""

from collections import Counter, defaultdict
from time import perf_counter

from .auditor import AllocationAuditor
from .matcher import ResourceComplementaryMatcher
from .model import AllocationError, CampConfig, ScheduleResult, frozen
from .node_allocator import NodeLocalResourceAllocator, local_job
from .placement import ResourceAwarePlacer
from .resource_profile import ResourceProfiles
from .resource_sensitivity import Sensitivity, classify_resource_sensitivity


def camp_schedule(cluster_state, sia_decision, profiles=None, config=None, *, mode="D"):
    """Build a whole-round proposal. Publication is the simulator adapter's job."""
    if mode not in {"A", "B", "C", "D"}:
        raise ValueError(f"unknown CAMP mode {mode}")
    config = config or CampConfig()
    profiles = profiles or ResourceProfiles()
    start = perf_counter()
    auditor = AllocationAuditor()
    stable = mode in {"C", "D"}
    auditor.validate_sia_decision(cluster_state, sia_decision, stable)
    placer = ResourceAwarePlacer(cluster_state, sia_decision, stable)
    loaded, classified, profile_log = {}, {}, {}
    for job, decision in sia_decision.jobs.items():
        config_key = decision.config
        profile = profiles.get(job, config_key)
        placement = placer.placements[job]
        node = cluster_state.nodes[placement[0]]
        proportional = node.proportional(len(placement))
        supported = (len(set(placement)) == 1 and decision.scale_unit == 1 and
                     (profile is None or (proportional.fits(profile.baseline)
                                          and profile.baseline.fits(proportional))))
        previous = cluster_state.prior_sensitivity.get((job, config_key))
        sensitivity = classify_resource_sensitivity(profile if supported else None, config, previous)
        classified[job] = sensitivity
        profile_log[job] = {
            "status": "eligible" if sensitivity.category != Sensitivity.UNKNOWN else (
                "unsupported topology or proportional quota" if not supported else sensitivity.reason),
            "source": profile.profile_source if profile else None,
            "version": profile.profile_version if profile else None,
            "confidence": profile.profile_confidence if profile else None,
            "projection_error": profile.projection_error if profile else None,
        }
        if sensitivity.category != Sensitivity.UNKNOWN:
            loaded[job] = profile
    allocator = NodeLocalResourceAllocator(config)
    matcher = ResourceComplementaryMatcher(cluster_state, sia_decision, loaded, classified,
                                            placer, allocator, config)
    pairing = matcher.match(stable)
    placement = placer.result()
    node_jobs = defaultdict(list)
    node_pairs = defaultdict(list)
    for pair in pairing.pairs:
        node_pairs[pair.node].append(pair)
    for job, physical in sorted(placement.placements.items()):
        for node, gpu_count in Counter(physical).items():
            node_jobs[node].append(local_job(cluster_state, sia_decision, loaded, classified,
                                             job, cluster_state.nodes[node], gpu_count))
    quotas, quota_reasons, rollback, fallback = {}, {}, [], {}
    optimize = mode in {"B", "D"}
    for node, jobs in node_jobs.items():
        capacity = cluster_state.nodes[node].capacity
        try:
            assigned, reasons, events = allocator.allocate(jobs, capacity, node_pairs[node], optimize)
        except AllocationError as error:
            if not optimize:
                raise
            assigned, reasons, events = allocator.proportional(jobs, capacity), {}, []
            fallback[node] = str(error)
        for job, quota in assigned.items():
            quotas[job, node] = quota
            quota_reasons[job, node] = reasons.get(job, "GPU-proportional")
        rollback.extend({"node": node, **event} for event in events)
    result = ScheduleResult(
        frozen({job: decision.config for job, decision in sia_decision.jobs.items()}),
        placement, frozen(quotas), frozen(classified), pairing,
        frozen({"profile": profile_log, "quota_reasons": quota_reasons,
                "rollback": rollback, "proportional_fallback": fallback,
                "elapsed_ms": (perf_counter() - start) * 1000}),
    )
    auditor.audit(cluster_state, sia_decision, result, loaded, strict=stable)
    return result
