"""CAMP's round-level scheduler, independent of the Sia simulator classes."""

from collections import Counter, defaultdict
from dataclasses import replace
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
    audit_start = perf_counter()
    auditor.validate_sia_decision(cluster_state, sia_decision, stable)
    audit_ms = (perf_counter() - audit_start) * 1000
    placer = ResourceAwarePlacer(cluster_state, sia_decision, stable)
    classification_start = perf_counter()
    loaded, classified, profile_log = {}, {}, {}
    for job, decision in sia_decision.jobs.items():
        config_key = decision.config
        profile = profiles.get(job, config_key)
        placement = placer.placements[job]
        node = cluster_state.nodes[placement[0]]
        supported = (len(set(placement)) == 1 and decision.scale_unit == 1 and
                     (profile is None or profile.supports(node, len(placement))))
        previous = cluster_state.prior_sensitivity.get((job, config_key))
        reference = (node.proportional(len(placement))
                     if supported and profile is not None and profile.uses_node_reference else None)
        sensitivity = classify_resource_sensitivity(profile if supported else None, config,
                                                    previous, baseline=reference)
        classified[job] = sensitivity
        profile_log[job] = {
            "status": "eligible" if sensitivity.category != Sensitivity.UNKNOWN else (
                "unsupported topology, RAM unit or proportional quota" if not supported else sensitivity.reason),
            "source": profile.profile_source if profile else None,
            "version": profile.profile_version if profile else None,
            "confidence": profile.profile_confidence if profile else None,
            "projection_error": profile.projection_error if profile else None,
            "kind": profile.profile_kind if profile else None,
            "input_scope": profile.input_scope if profile else None,
            "ram_unit": node.ram_unit,
            "proportional_on_initial_node": (None if reference is None else
                                             {"cpu": reference.cpu, "ram": reference.ram}),
        }
        if sensitivity.category != Sensitivity.UNKNOWN:
            loaded[job] = profile
    classification_ms = (perf_counter() - classification_start) * 1000
    allocator = NodeLocalResourceAllocator(config)
    matcher = ResourceComplementaryMatcher(cluster_state, sia_decision, loaded, classified,
                                            placer, allocator, config)
    pairing = matcher.match(stable)
    placement = placer.result()
    allocation_start = perf_counter()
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
    timing = {
        "classification_ms": classification_ms,
        "candidate_generation_ms": pairing.diagnostics.candidate_generation_ms,
        "pairing_ms": pairing.diagnostics.elapsed_ms,
        "node_checks_ms": pairing.diagnostics.node_checks_ms,
        "local_allocation_ms": (perf_counter() - allocation_start) * 1000,
        "rollback_ms": allocator.rollback_ms,
    }
    diagnostics = {
        "profile": profile_log, "quota_reasons": quota_reasons,
        "rollback": rollback, "proportional_fallback": fallback, "timing": timing,
        "local_allocator": config.local_allocator, "pairing_version": config.pairing_version,
        "marginal_updates": allocator.marginal_updates,
        "marginal_checks": allocator.marginal_checks,
        "peak_marginal_candidates": allocator.peak_marginal_candidates,
    }
    result = ScheduleResult(
        frozen({job: decision.config for job, decision in sia_decision.jobs.items()}),
        placement, frozen(quotas), frozen(classified), pairing,
        frozen(diagnostics),
    )
    audit_start = perf_counter()
    auditor.audit(cluster_state, sia_decision, result, loaded, strict=stable)
    timing["audit_ms"] = audit_ms + (perf_counter() - audit_start) * 1000
    timing["total_ms"] = (perf_counter() - start) * 1000
    # Publish diagnostics after the independent audit completes.
    diagnostics["elapsed_ms"] = timing["total_ms"]
    return replace(result, diagnostics=frozen(diagnostics))
