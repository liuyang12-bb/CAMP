"""Sia Allocation and a reproducible finite-work closed-loop execution model."""

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import io
import json
import math
from statistics import mean
from time import perf_counter

import numpy as np

from applications import APPLICATIONS
from camp import camp_schedule
from camp.model import (EPS, RAM_SYNERGY, ZERO, AllocationError, CampConfig, ClusterState,
                        GPUConfig, JobDecision, Node, Resources, SiaDecision)
from camp.node_allocator import local_job, total
from camp.oracle import discrete_oracle
from camp.placement import unchanged
from camp.resource_profile import make_profile
from camp.resource_sensitivity import Sensitivity
from camp.simulator import baseline_goodput, effective_batch, native_transition, round_log
from camp_synergy_experiment import RecordingSia
from job import Job
from utils import JobInfo, NodeInfo

from .inputs import ARRIVALS, NODE_COUNTS, NODE_WIDTH, response


GPU = "nvidia.com/gpu"
STEP = 120
CONFIG = CampConfig(allow_simulation_profiles=True, local_allocator="v2")
MAX_SIM_SECONDS = 24 * 3600


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass
class RunningJob:
    remaining: float
    checkpoint_s: float = 0
    service_gpu_s: float = 0
    restarts: int = 0
    completion: float | None = None


@lru_cache(maxsize=None)
def model(application, gpu_count, batch):
    """Sia rigid throughput input and native effective batch/rescale semantics."""
    traces = {gpu: APPLICATIONS[gpu][application] for gpu in NODE_COUNTS}
    with redirect_stdout(io.StringIO()):
        job = Job(application, traces, 0, target_num_replicas=gpu_count,
                  target_batch_size=batch, category="rigid")
        job.disable_bsz_tuning()
        throughputs = job.get_throughputs(dict.fromkeys(NODE_COUNTS, NODE_WIDTH))
        configurations = {}
        for gpu, app in traces.items():
            assert gpu_count in app.placements.placement.values
            preview = native_transition(job, None, (gpu, [0] * gpu_count), 1)
            key = GPUConfig(gpu, gpu_count, effective_batch(preview), "dp")
            rate = baseline_goodput(preview)
            if not (math.isfinite(rate) and rate > 0 and throughputs[gpu] > 0):
                raise ValueError(f"invalid native trace result for {application} on {gpu}")
            configurations[gpu] = key, rate, float(preview.rescale_time)
    return throughputs, configurations


class SharedProfiles:
    def __init__(self, jobs, catalog, control=None):
        self.jobs = {j.job_id: j for j in jobs}
        self.catalog = catalog
        self.control = control
        self.get = lru_cache(maxsize=None)(self._get)

    def _get(self, job, config):
        if self.control == "missing_profiles":
            return None
        row = self.jobs[job]
        if config != model(row.application, row.requested_gpu_count,
                           row.requested_batch_size)[1][config.gpu_type][0]:
            return None
        template = "res18_1" if self.control == "identical_response" else row.synergy_template
        entry = self.catalog["templates"][template]
        matrix = response(entry)
        source = f'Synergy {entry["path"]} sha256={entry["sha256"]}'
        if self.control == "flat_response":
            matrix = dict.fromkeys(matrix, 1)
            source = "synthetic_debug: uniform flat negative control"
        floor = Resources(min(p.cpu for p in matrix), min(p.ram for p in matrix))
        return make_profile(job, config, Resources(*self.catalog["reference_point"]), floor,
                            matrix, source, None, self.catalog["revision"],
                            quantity_scope="per_gpu", ram_unit=RAM_SYNERGY,
                            profile_kind="shared_normalized_template")

    def floor(self, job, decision):
        profile = self.get(job, decision.config)
        return profile.minimum if profile else ZERO


def make_nodes(rows):
    nodes = {}
    for row in rows:
        key = row["gpu_type"], row["node_index"]
        nodes[key] = Node(key, row["gpu_count"],
                          Resources(row["cpu_cores"], row["ram_synergy_units"]), RAM_SYNERGY)
    assert len(nodes) == 20 and sum(n.gpus for n in nodes.values()) == 80
    assert Counter(n[0] for n in nodes) == NODE_COUNTS
    return nodes


class SiaRound:
    def __init__(self):
        with redirect_stdout(io.StringIO()):
            self.policy = RecordingSia(p_fairness=-0.5)
            self.policy.populate_valid_configs(NODE_COUNTS, dict.fromkeys(NODE_COUNTS, NODE_WIDTH),
                                               NODE_COUNTS)
        self.nodes = {gpu: {i: NodeInfo({GPU: NODE_WIDTH}, False) for i in range(n)}
                      for gpu, n in NODE_COUNTS.items()}

    def solve(self, jobs, progress, now, previous):
        infos = {}
        if not jobs:
            return {}, SiaDecision({}, {})
        for row in jobs:
            job = row.job_id
            live = progress[job]
            info = JobInfo({GPU: 1}, None, row.arrival_s, live.service_gpu_s,
                           dict.fromkeys(NODE_COUNTS, 0),
                           dict.fromkeys(NODE_COUNTS, row.requested_gpu_count), category="rigid")
            info.scaling_underway = live.checkpoint_s > EPS and job in previous
            info.num_restarts = live.restarts
            info.age = now - row.arrival_s
            info.cluster_throughput_ratios = model(row.application, row.requested_gpu_count,
                                                   row.requested_batch_size)[0]
            infos[job] = info
        native_before = {j: (p[0][0], [n[1] for n in p]) for j, p in previous.items()}
        checkpoint = {k: dict(v) for k, v in self.policy.prev_allocs_v2.items()}
        self.before_solve = (checkpoint, len(self.policy.objective_values),
                             len(self.policy.effective_gpus))
        with redirect_stdout(io.StringIO()):
            result = self.policy.optimize(infos, self.nodes, native_before)
        raw = {j: None if alloc is None else (alloc[0], tuple(map(int, alloc[1])))
               for j, alloc in self.policy.captured.items()}
        chosen, physical = {}, {}
        for row in jobs:
            job = row.job_id
            if raw[job] is None:
                continue
            gpu, (logical, count) = raw[job]
            key, rate, _ = model(row.application, count, row.requested_batch_size)[1][gpu]
            assert count == row.requested_gpu_count
            chosen[job] = JobDecision(key, logical, category="rigid", base_goodput=rate,
                                      checkpoint=infos[job].scaling_underway)
            physical[job] = tuple((gpu, int(n)) for n in result[job][1])
        return raw, SiaDecision(chosen, physical)

    def discard(self):
        before, objectives, effective = self.before_solve
        self.policy.prev_allocs_v2 = before
        del self.policy.objective_values[objectives:]
        del self.policy.effective_gpus[effective:]


def state_for(nodes, previous, progress, profiles):
    allocated = {} if previous is None else previous.placement.placements
    active = {j: p for j, p in allocated.items() if progress[j].completion is None}
    if not active:
        return ClusterState(nodes)
    quotas = {k: q for k, q in previous.quotas.items() if k[0] in active}
    ram = {}
    for (j, n), q in quotas.items():
        profile = profiles.get(j, previous.configs[j])
        # Simulated RAM usage uses the source minimum, capped at the allocated
        # footprint. No telemetry derived from a real device is assumed.
        if profile is not None:
            ram[j, n] = min(q.ram, profile.minimum.ram)
    prior = {(j, previous.configs[j]): previous.sensitivities[j].category for j in active}
    locks = frozenset(j for j in active if progress[j].checkpoint_s > EPS)
    return ClusterState(nodes, active, quotas, ram, prior, locks)


def legal_choices(state, sia, result, profiles):
    residents = Counter(node for loc in sia.native.values() for node in loc)
    camp_residents = Counter(node for loc in result.placement.placements.values() for node in loc)
    used = defaultdict(lambda: ZERO)
    for (_, node), quota in result.quotas.items():
        used[node] += quota
    stats, details = Counter(), {}
    for job, item in sia.jobs.items():
        requested = item.config.gpu_count
        own = Counter(sia.native[job])
        camp_own = Counter(result.placement.placements[job])
        known = profiles.get(job, item.config)
        native = []
        revised = []
        pinned = unchanged(item, state.previous.get(job))
        for node, host in state.nodes.items():
            if node[0] != item.config.gpu_type:
                continue
            if host.gpus - residents[node] + own[node] >= requested:
                native.append(node)
            if pinned and not camp_own[node]:
                continue
            if host.gpus - camp_residents[node] + camp_own[node] < requested:
                continue
            budget = used[node] - result.quotas.get((job, node), ZERO)
            floor = known.minimum if known is not None else host.proportional(requested)
            if (budget + floor).fits(host.capacity):
                revised.append(node)
        diverse = len({state.nodes[n].capacity for n in revised}) > 1
        stats.update(sia_legal_nodes=len(native), camp_legal_nodes=len(revised),
                     jobs_with_multiple_sia_nodes=int(len(native) > 1),
                     jobs_with_multiple_camp_nodes=int(len(revised) > 1),
                     jobs_with_heterogeneous_options=int(diverse))
        details[job] = {"sia": native, "camp": revised, "heterogeneous": diverse}
    return dict(stats), details


def observe(state, sia, result, profiles):
    entries = defaultdict(list)
    rates = {}
    current_profiles = {j: profiles.get(j, cfg) for j, cfg in result.configs.items()}
    for j, placement in result.placement.placements.items():
        (node, count), = Counter(placement).items()
        entry = local_job(state, sia, current_profiles, result.sensitivities, j, state.nodes[node], count)
        rates[j] = entry.goodput(result.quotas[j, node])
        entries[node].append(entry)
    oracle = {}
    for node, items in entries.items():
        cap = state.nodes[node].capacity
        optimum = discrete_oracle(items, cap, realized={
            item.job: result.quotas[item.job, node] for item in items})
        realized = sum(rates[j.job] for j in items)
        assert optimum >= realized - EPS
        oracle[str(node)] = optimum
    aggregate = sum(rates.values())
    return rates, oracle, aggregate


def decide(state, sia, raw, profiles, arm):
    result = camp_schedule(state, sia, profiles, CONFIG, mode=arm)
    assert result.configs == {j: d.config for j, d in sia.jobs.items()}
    rates, oracle, aggregate = observe(state, sia, result, profiles)
    for n, node in state.nodes.items():
        assert total(q for (j, k), q in result.quotas.items() if k == n).fits(node.capacity)
    setup, details = legal_choices(state, sia, result, profiles)
    diagnostics = round_log(raw, result)
    for j, entry in diagnostics["profile"].items():
        original = profiles.jobs[j].synergy_template
        entry["synergy_template"] = "res18_1" if profiles.control == "identical_response" else original
        entry["application"] = profiles.jobs[j].application
        entry["profile_mapping_mode"] = ("fallback" if entry["status"] != "eligible" else
                                         "synthetic_debug" if profiles.control == "flat_response" else
                                         "shared_normalized_template")
    diagnostics["job_goodput"] = rates
    diagnostics["allocation_sha256"] = _hash(raw)
    diagnostics["per_job_legal_nodes"] = details
    diagnostics["oracle_by_node"] = oracle
    totals = {}
    for n in state.nodes:
        q = total(x for (j, node), x in result.quotas.items() if node == n)
        totals[str(n)] = {**asdict(q),
                          "cpu_utilization": q.cpu / state.nodes[n].capacity.cpu,
                          "ram_utilization": q.ram / state.nodes[n].capacity.ram}
    diagnostics["node_totals"] = totals
    trials = result.pairing.diagnostics
    selected = [t for t in trials.node_trials if t["selected"]]
    scalar = {
        "aggregate_goodput": aggregate, "oracle_goodput": sum(oracle.values()),
        "oracle_gap": max(0.0, 1 - aggregate / max(sum(oracle.values()), EPS)) if rates else 0.0,
        "pair_count": len(result.pairing.pairs), "pair_success_rate": trials.success_rate,
        "pair_gain": sum(p.gain for p in result.pairing.pairs),
        "pair_checks": trials.candidate_checks, "pair_node_checks": trials.node_checks,
        "jobs_with_compatible_candidates": trials.jobs_with_partner,
        "node_gain": sum(t["node_goodput_after"] - t["node_goodput_before"] for t in selected),
        "third_party_loss": sum(max(0, -d) for t in selected
                                for d in t["other_jobs_goodput_change"].values()),
        "pair_nodes_passed": sum(t["feasibility"] for t in trials.node_trials),
        "cpu_allocated": sum(q["cpu"] for q in totals.values()),
        "ram_allocated": sum(q["ram"] for q in totals.values()),
        "cpu_utilization": (sum(q["cpu"] for q in totals.values())
                            / sum(n.capacity.cpu for n in state.nodes.values())),
        "ram_utilization": (sum(q["ram"] for q in totals.values())
                            / sum(n.capacity.ram for n in state.nodes.values())),
        "rollback_count": len(result.diagnostics["rollback"]),
        "camp_ms": result.diagnostics["elapsed_ms"],
        "new_placement_changes": sum(p != sia.native[j]
                                     for j, p in result.placement.placements.items()),
        "profile_count": sum(s.category != Sensitivity.UNKNOWN for s in result.sensitivities.values()),
        **setup,
    }
    scalar["gpu_utilization"] = sum(map(len, result.placement.placements.values())) / 80
    return result, rates, scalar, diagnostics


def fixed_inputs(jobs):
    result = []
    for now in ARRIVALS:
        active = [j for j in jobs if j.arrival_s <= now]
        cold = {j.job_id: RunningJob(1) for j in active}
        start = perf_counter()
        raw, sia = SiaRound().solve(active, cold, now, {})
        elapsed = (perf_counter() - start) * 1000
        result.append((now, raw, sia, elapsed))
    return result


def fixed(nodes, frozen_inputs, profiles, arm, emit):
    stats = []
    for now, raw, sia, sia_ms in frozen_inputs:
        _, _, metrics, details = decide(ClusterState(nodes), sia, raw, profiles, arm)
        metrics.update({"sia_ms": sia_ms, "scheduler_ms": sia_ms + metrics["camp_ms"]})
        emit({"time": now, "metrics": metrics, **details})
        stats.append(metrics)
    return {**{key: mean(s[key] for s in stats) for key in stats[0]},
            "snapshots": stats}


def closed(nodes, jobs, profiles, arm, emit):
    roster = {j.job_id: j for j in jobs}
    progress = {}
    for row in jobs:
        reference = model(row.application, row.requested_gpu_count,
                          row.requested_batch_size)[1]["rtx"][1]
        progress[row.job_id] = RunningJob(reference * row.reference_work_s)
    sia_policy = SiaRound()
    plan = None
    rates = {}
    now = 0
    history = []
    resource_seconds = defaultdict(lambda: ZERO)
    job_gpu_seconds = Counter()
    job_progress = Counter()
    previous_rates = {}
    raw_hashes = []
    rejects = 0
    migrations = 0
    rejection_causes = Counter()
    while now < MAX_SIM_SECONDS:
        ready = [row for row in jobs if row.arrival_s <= now and progress[row.job_id].completion is None]
        if not ready and all(p.completion is not None for p in progress.values()):
            break
        state = state_for(nodes, plan, progress, profiles)
        if ready:
            start = perf_counter()
            raw, sia = sia_policy.solve(ready, progress, now, state.previous)
            sia_ms = (perf_counter() - start) * 1000
            raw_hashes.append(_hash(raw))
            try:
                proposed, next_rates, metrics, details = decide(state, sia, raw, profiles, arm)
            except AllocationError as error:
                rejects += 1
                rejection_causes[str(error)] += 1
                sia_policy.discard()
                emit({"time": now, "rejected": str(error), "sia_allocation": raw,
                      "allocation_sha256": raw_hashes[-1]})
            else:
                metrics.update({"sia_ms": sia_ms, "scheduler_ms": sia_ms + metrics["camp_ms"]})
                for job, assignment in proposed.placement.placements.items():
                    old = state.previous.get(job)
                    live = progress[job]
                    if old and old != assignment:
                        migrations += 1
                    if not old or old[0][0] != assignment[0][0]:
                        row = roster[job]
                        native = model(row.application, row.requested_gpu_count,
                                       row.requested_batch_size)[1][assignment[0][0]]
                        live.checkpoint_s = native[2]
                        if job in previous_rates:
                            live.restarts += 1
                    previous_rates[job] = next_rates[job]
                for job in state.previous.keys() - proposed.configs.keys():
                    progress[job].checkpoint_s = 0
                emit({"time": now, "metrics": metrics, **details})
                history.append(metrics)
                plan, rates = proposed, next_rates
        else:
            plan = None
            rates = {}
        next_t = now + STEP
        for job, rate in rates.items():
            live = progress[job]
            if live.completion is not None:
                continue
            wall = min(STEP, live.checkpoint_s + live.remaining / rate)
            checkpoint = min(wall, live.checkpoint_s)
            live.checkpoint_s -= checkpoint
            runtime = max(0, wall - checkpoint)
            amount = min(live.remaining, runtime * rate)
            live.remaining -= amount
            if live.remaining < EPS:
                live.completion = now + wall
            live.service_gpu_s += wall * roster[job].requested_gpu_count
            job_gpu_seconds[job] += wall * roster[job].requested_gpu_count
            job_progress[job] += amount
            for node in set(plan.placement.placements[job]):
                resource_seconds[node] += plan.quotas[job, node] * wall
        now = next_t
    if any(p.completion is None for p in progress.values()):
        raise RuntimeError(f"closed-loop simulation horizon exceeded: {rejection_causes}")
    jcts = {j: p.completion - roster[j].arrival_s for j, p in progress.items()}
    makespan = max(p.completion for p in progress.values())
    result = {k: mean(x[k] for x in history) for k in history[0]}
    time_avg = total(resource_seconds.values()) * (1 / makespan)
    capacity = total(n.capacity for n in nodes.values())
    host_means = {}
    for node, host in nodes.items():
        avg = resource_seconds[node] * (1 / makespan)
        host_means[str(node)] = {**asdict(avg), "cpu_utilization": avg.cpu / host.capacity.cpu,
                                 "ram_utilization": avg.ram / host.capacity.ram}
    # Preserve terminal ordering and avoid counting the trailing tick as cluster makespan.
    result.update({"aggregate_goodput": sum(job_progress.values()) / makespan,
                   "mean_jct_s": mean(jcts.values()), "p50_jct_s": float(np.percentile(list(jcts.values()), 50)),
                   "p95_jct_s": float(np.percentile(list(jcts.values()), 95)),
                   "p99_jct_s": float(np.percentile(list(jcts.values()), 99)),
                   "makespan_s": makespan, "gpu_utilization": sum(job_gpu_seconds.values()) / (80 * makespan),
                   "gpu_idle_s": 80 * makespan - sum(job_gpu_seconds.values()),
                   "cpu_allocated": time_avg.cpu, "ram_allocated": time_avg.ram,
                   "cpu_utilization": time_avg.cpu / capacity.cpu,
                   "ram_utilization": time_avg.ram / capacity.ram,
                   "time_average_resources_by_node": host_means,
                   "placement_changes_between_rounds": migrations,
                   "rollback_count": sum(x["rollback_count"] for x in history),
                   "rejected_rounds": rejects, "rejection_causes": dict(rejection_causes),
                   "allocation_sequence_sha256": _hash(raw_hashes), "rounds": len(raw_hashes),
                   "job_jct_s": jcts, "job_goodput": {j: job_progress[j] / jcts[j] for j in jcts}})
    return result
