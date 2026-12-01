"""Connect CAMP to Sia's allocation, native job transitions, and training clock."""

from collections import Counter
from copy import copy
from dataclasses import asdict
from threading import RLock

from cluster import Cluster
from sia import SiaPolicy

from . import camp_schedule
from .auditor import AllocationAuditor
from .model import (
    AllocationError, CampConfig, ClusterState, GPUConfig, JobDecision,
    Node, Resources, SiaDecision, ZERO,
)
from .resource_sensitivity import Sensitivity


def _physical(allocation):
    cluster, nodes = allocation
    return tuple((cluster, int(n)) for n in nodes)


def effective_batch(job):
    groups = sum(job.placement) // job.num_stages
    return int(groups * job.atomic_bsz * (job.accum_steps + 1))


def native_transition(job, old, new, max_nodes):
    """Preview the native Cluster/Job transition using an isolated job copy."""
    preview = copy(job)
    preview.migrate_events = []
    preview.rescale_events = []
    gpu_type, nodes = new
    if old != new:
        placement = list(Counter(nodes).values())
        if len(placement) > max_nodes:
            # Match Cluster.optimize_policy's trace-size fold for large clusters.
            gpus = len(nodes)
            width = (gpus + max_nodes - 1) // max_nodes
            placement = [min(width, left) for left in range(gpus, 0, -width)]
        if preview.current_cluster != gpu_type:
            preview.migrate(gpu_type, placement)
        else:
            preview.reallocate(placement)
    return preview


def baseline_goodput(job):
    app = job.applications[job.current_cluster]
    batch = effective_batch(job)
    grad_sqr, grad_var = app.get_grad_stats(batch, job.epoch)
    gain = (grad_var + grad_sqr) / (grad_var / (batch / app.init_batch_size) + grad_sqr)
    query = job.atomic_bsz
    if job.num_stages > 1:
        query *= job.accum_steps + 1
    step, sync = app.get_throughput(job.placement, query)
    accum = job.accum_steps if job.num_stages == 1 else 0
    return float(job.calibration_factor * gain / (step + (step - sync) * accum))


class CampPolicy(SiaPolicy):
    def finalize_placements(self, job_allocs, job_placements, jobs):
        return self._camp_plan(job_allocs, job_placements, jobs)


class CampCluster(Cluster):
    def __init__(self, workload, policy, num_nodes, ngpus_per_node, max_physical_nodes,
                 *, capacities, profiles, config=None, mode="D"):
        if not isinstance(policy, CampPolicy):
            raise TypeError("CampCluster requires a CampPolicy")
        super().__init__(workload, policy, num_nodes, ngpus_per_node, max_physical_nodes)
        self.camp_profiles = profiles
        self.camp_config = config or CampConfig()
        self.camp_mode = mode
        self.camp_nodes = {
            (gpu, index): Node((gpu, index), width, capacities[gpu])
            for gpu, width in ngpus_per_node.items() for index in range(num_nodes[gpu])
        }
        self.camp_quotas = {}
        self.camp_history = {}
        self.camp_rounds = []
        self.camp_ram_usage = {}
        self.camp_service = {}
        self._camp_lock = RLock()

    def step(self, seconds=60):
        with self._camp_lock:
            return super().step(seconds)

    def optimize_policy(self):
        with self._camp_lock:
            return self._atomic_optimize_policy()

    def step_log(self):
        super().step_log()
        if self.camp_rounds and self.camp_rounds[-1][0] == self.current_time:
            _, raw, _, result = self.camp_rounds[-1]
            self.logs[-1]["camp"] = round_log(raw, result)

    def _atomic_optimize_policy(self):
        # Stage Sia solver history, job transitions and quota changes off the live state.
        shadow = copy(self)
        shadow.allocations = dict(self.allocations)
        shadow.policy = copy(self.policy)
        shadow.policy.prev_allocs_v2 = {
            kind: dict(values) for kind, values in self.policy.prev_allocs_v2.items()
        }
        shadow.policy.objective_values = list(self.policy.objective_values)
        shadow.policy.effective_gpus = list(self.policy.effective_gpus)
        shadow.jobs = [copy(job) for job in self.jobs]
        for job in shadow.jobs:
            job.contention = list(job.contention)
            job.rescale_events = list(job.rescale_events)
            job.migrate_events = list(job.migrate_events)
        shadow._camp_pending = None
        shadow.policy._camp_plan = shadow._plan
        events = super(CampCluster, shadow).optimize_policy()
        del shadow.policy._camp_plan
        if shadow._camp_pending is not None:
            state, sia, result, raw = shadow._camp_pending
            shadow._verify_native_result(state, sia, result)
            shadow.camp_quotas = result.quotas
            shadow.camp_history = {
                (job, key): result.sensitivities[job].category for job, key in result.configs.items()
            }
            shadow.camp_rounds = [*self.camp_rounds, (self.current_time, raw, sia, result)]
        else:
            shadow.camp_quotas = {}
        del shadow._camp_pending
        self.__dict__.update(shadow.__dict__)
        return events

    def _plan(self, job_allocs, native, job_infos):
        by_name = {job.name: job for job in self.jobs}
        physical, selected = {}, {}
        for name, raw in job_allocs.items():
            if raw is None:
                continue
            gpu_type, (nodes, gpus) = raw
            previous = self.allocations.get(name)
            preview = native_transition(by_name[name], previous, native[name],
                                        self.max_physical_nodes[gpu_type])
            unit = preview.applications[gpu_type].num_stages
            key = GPUConfig(gpu_type, int(gpus), effective_batch(preview), "pmp" if unit > 1 else "dp")
            info = job_infos.get(name)
            category = info.category if info else by_name[name].category
            service_floor, protect_placement = self.camp_service.get(name, (ZERO, False))
            selected[name] = JobDecision(key, int(nodes), unit, category, baseline_goodput(preview),
                                         bool(info and info.scaling_underway),
                                         service_floor, protect_placement)
            physical[name] = _physical(native[name])
        locks = frozenset(j for j, info in job_infos.items() if info.scaling_underway)
        ram_usage = {key: usage + self.camp_config.ram_headroom
                     for key, usage in self.camp_ram_usage.items()}
        services = frozenset(name for name in job_infos if name in self.camp_service)
        state = ClusterState(self.camp_nodes,
                             {j: _physical(p) for j, p in self.allocations.items()},
                             self.camp_quotas, ram_usage, self.camp_history, locks, services)
        sia = SiaDecision(selected, physical, self.policy.smart_placement)
        result = camp_schedule(state, sia, self.camp_profiles, self.camp_config, mode=self.camp_mode)
        self._camp_pending = state, sia, result, dict(job_allocs)
        return {
            j: (selected[j].config.gpu_type, [node[1] for node in result.placement.placements[j]])
            if j in selected else p
            for j, p in native.items()
        }

    def _verify_native_result(self, state, sia, result):
        jobs = {job.name: job for job in self.jobs}
        loaded, effective = {}, {}
        for job in self.jobs:
            job._camp_resource_rate = None
        for name, key in result.configs.items():
            job = jobs[name]
            if job.completion_time is None:
                effective[name] = effective_batch(job)
            else:
                # Common-decision replay can reserve a completed job's recorded slot.
                effective[name] = key.batch_size
            locations = result.placement.placements[name]
            if _physical(self.allocations[name]) != locations:
                raise AllocationError(f"Sia transition changed physical allocation of {name}")
            if result.sensitivities[name].category == Sensitivity.UNKNOWN:
                continue
            profile = self.camp_profiles.get(name, key)
            loaded[name] = profile
            node = locations[0]
            quota = result.quotas[name, node]
            proportional = self.camp_nodes[node].proportional(len(locations))
            if profile.supports(self.camp_nodes[node], len(locations)):
                job._camp_resource_rate = (key.batch_size, profile.execution_ratio(quota, proportional))
        AllocationAuditor().audit(state, sia, result, loaded, strict=self.camp_mode in {"C", "D"},
                                  effective_batches=effective)


def parse_capacities(values):
    """Read GPU partition to [CPU cores, RAM GiB] from a decoded JSON object."""
    return {gpu: Resources(*quota) for gpu, quota in values.items()}


def round_log(raw, result):
    diagnostics = result.pairing.diagnostics
    return {
        "sia_allocation": {job: None if allocation is None else
                           (allocation[0], tuple(int(n) for n in allocation[1]))
                           for job, allocation in raw.items()},
        "configs": {j: asdict(q) for j, q in result.configs.items()},
        "placements": dict(result.placement.placements),
        "placement_reasons": dict(result.placement.reasons),
        "sensitivity": {j: asdict(s) for j, s in result.sensitivities.items()},
        "profile": dict(result.diagnostics["profile"]),
        "quotas": [{"job": j, "node": n, **asdict(q),
                    "reason": result.diagnostics["quota_reasons"][j, n]}
                   for (j, n), q in sorted(result.quotas.items())],
        "pairs": [asdict(p) for p in result.pairing.pairs],
        "pairing": {"candidate_checks": diagnostics.candidate_checks,
                    "node_checks": diagnostics.node_checks,
                    "jobs_with_partner": diagnostics.jobs_with_partner,
                    "eligible_jobs": diagnostics.eligible_jobs,
                    "success_rate": diagnostics.success_rate,
                    "elapsed_ms": diagnostics.elapsed_ms,
                    "node_trials": diagnostics.node_trials,
                    "unmatched_reasons": dict(diagnostics.unmatched_reasons)},
        "rollback": [{**e, "reclaimed": asdict(e["reclaimed"])}
                     for e in result.diagnostics["rollback"]],
        "proportional_fallback": [{"node": n, "reason": why}
                                  for n, why in result.diagnostics["proportional_fallback"].items()],
        "elapsed_ms": result.diagnostics["elapsed_ms"],
        "timing": result.diagnostics["timing"],
        "local_allocator": result.diagnostics["local_allocator"],
        "pairing_version": result.diagnostics["pairing_version"],
        "marginal_updates": result.diagnostics["marginal_updates"],
        "marginal_checks": result.diagnostics["marginal_checks"],
        "peak_marginal_candidates": result.diagnostics["peak_marginal_candidates"],
    }
