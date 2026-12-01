"""Reproduce the 12-job fixed-Sia-allocation smoke experiment."""

import argparse
from collections import Counter, defaultdict
from copy import copy, deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import simulator_config as sim_config
from camp.model import CampConfig, ClusterState, Resources
from camp.node_allocator import local_job
from camp.oracle import discrete_oracle
from camp.resource_profile import ResourceProfiles, make_profile
from camp.simulator import CampCluster, CampPolicy, round_log


NODES = {"aws": 2, "rtx": 2}
WIDTH = {"aws": 4, "rtx": 8}
CAPACITIES = {gpu: Resources(3 * width, 4 * width) for gpu, width in WIDTH.items()}
BASELINE = "aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70"


def workload():
    apps = ("cifar10", "deepspeech2", "imagenet", "bert")
    batches = (128, 80, 256, 128)
    return pd.DataFrame([
        {"name": f"{app}-{i}", "application": app, "time": 0,
         "num_replicas": 1 if app == "bert" else 2,
         "batch_size": batch, "category": "rigid"}
        for i, (app, batch) in enumerate(zip(apps * 3, batches * 3))
    ])


class SharedAllocation(CampPolicy):
    """Replay one captured Sia MIP output and its original placement."""

    def optimize(self, jobs, nodes, base_allocations):
        raw, proposed = self.recorded
        return self.finalize_placements(raw, proposed, jobs)


def initial_cluster(policy, profiles=None, mode="A"):
    policy.populate_valid_configs(NODES, WIDTH, NODES)
    cluster = CampCluster(workload(), policy, NODES, WIDTH, NODES,
                          capacities=CAPACITIES, profiles=profiles or ResourceProfiles(), mode=mode)
    for job in cluster.jobs:
        job.seed_profiles_rigid(WIDTH)
    return cluster


def capture_sia():
    cluster = initial_cluster(CampPolicy(p_fairness=-0.5))
    template = copy(cluster)
    start = perf_counter()
    cluster.optimize_policy()
    time_ms = (perf_counter() - start) * 1000
    _, raw, decision, _ = cluster.camp_rounds[-1]
    if len(raw) != 12 or any(item is None for item in raw.values()):
        raise RuntimeError("experiment requires Sia to select all 12 jobs at admission")
    return raw, cluster.allocations, decision, time_ms, template


def synthetic_profiles(sia):
    # Test-only joint bottleneck surfaces. A manifest used for performance evidence
    # must supply measurements or a validated target-domain projection.
    targets = (Resources(9, 5), Resources(3, 11), Resources(8, 10), Resources(3, 4))
    # Mix classes across jobs of the same application so native packing can
    # separate compatible jobs even when Sia chooses the same GPU type.
    classes = (0, 1, 2, 3, 1, 0, 2, 0, 3, 1, 2, 3)
    profiles = []
    for job, decision in sia.jobs.items():
        scale = decision.config.gpu_count / 2
        selected = targets[classes[int(job.rsplit("-", 1)[1])]] * scale
        target = Resources(round(selected.cpu), round(selected.ram))
        matrix = {Resources(c, r): .2 + .8 * min(1, c / target.cpu, r / target.ram)
                  for c in range(1, 13) for r in range(1, 17)}
        profiles.append(make_profile(job, decision.config, Resources(6, 8) * scale, Resources(1, 1),
                                     matrix, "synthetic smoke fixture", None, "1",
                                     profile_kind="synthetic_debug"))
    return ResourceProfiles(profiles)


def run_mode(mode, raw, native, authority, profiles, template):
    policy = SharedAllocation()
    policy.recorded = (raw, native)
    cluster = copy(template)
    cluster.policy = policy
    cluster.camp_profiles = profiles
    cluster.camp_config = CampConfig(allow_simulation_profiles=True)
    cluster.camp_mode = mode
    cluster.jobs = [copy(job) for job in template.jobs]
    for job in cluster.jobs:
        job.profiles = deepcopy(job.profiles)
        job.perf_params = dict(job.perf_params)
        job.epoch_duration = []
    start = perf_counter()
    cluster.optimize_policy()
    decision_ms = (perf_counter() - start) * 1000
    _, observed, sia, result = cluster.camp_rounds[-1]
    if observed != raw or result.configs != {j: d.config for j, d in authority.jobs.items()}:
        raise RuntimeError("shared Allocation or effective Batch Size changed")
    state = ClusterState(cluster.camp_nodes)
    by_node = defaultdict(list)
    known = {j: profiles.get(j, q) for j, q in result.configs.items()
             if result.diagnostics["profile"][j]["status"] == "eligible"}
    for j, placements in result.placement.placements.items():
        for n, g in Counter(placements).items():
            by_node[n].append(local_job(state, sia, known, result.sensitivities, j,
                                        state.nodes[n], g))
    oracle = {}
    for n, jobs in by_node.items():
        actual = sum(j.goodput(result.quotas[j.job, n]) for j in jobs if sia.jobs[j.job].logical_nodes == 1)
        local_jobs = [j for j in jobs if sia.jobs[j.job].logical_nodes == 1]
        best = discrete_oracle(local_jobs, state.nodes[n].capacity) if local_jobs else 0
        oracle[str(n)] = {"achieved": actual, "oracle": best,
                          "gap_fraction": (best - actual) / best if best else 0}
    # This controlled cohort has no further allocation decisions. Job.step is
    # still Sia's training kernel, including startup delay and progress updates.
    cluster.step_jobs_sequential(1_000_000)
    if not cluster.all_complete():
        unfinished = [job.name for job in cluster.jobs if job.completion_time is None]
        raise RuntimeError(f"unfinished cohort by the simulation horizon: {unfinished}")
    jct = {job.name: float(job.completion_time - job.submission_time) for job in cluster.jobs}
    makespan = max(jct.values())
    gpu_seconds = sum(len(result.placement.placements[j]) * seconds for j, seconds in jct.items())
    total_gpu_seconds = sum(n.gpus for n in cluster.camp_nodes.values()) * makespan
    pair_diag = result.pairing.diagnostics
    metrics = {
        "aggregate_initial_goodput": sum(o["achieved"] for o in oracle.values()),
        "realized_progress_per_second": sum(job.progress for job in cluster.jobs) / makespan,
        "mean_jct_s": float(np.mean(list(jct.values()))),
        "p95_jct_s": float(np.percentile(list(jct.values()), 95)),
        "p99_jct_s": float(np.percentile(list(jct.values()), 99)),
        "makespan_s": makespan,
        "gpu_idle_seconds": total_gpu_seconds - gpu_seconds,
        "gpu_checkpoint_seconds": sum(job.wasted_gpu_seconds for job in cluster.jobs),
        "placement_migrations": sum(max(0, len(job.migrate_events) - 1) for job in cluster.jobs),
        "jobs_placed_on_different_nodes_at_admission": sum(
            result.placement.placements[j] != authority.native[j] for j in result.configs),
        "pair_count": len(result.pairing.pairs),
        "pair_success_rate": pair_diag.success_rate,
        "rollback_count": len(result.diagnostics["rollback"]),
        "decision_ms": decision_ms,
        "camp_algorithm_ms": result.diagnostics["elapsed_ms"],
        "oracle_by_node": oracle,
        "jct_s": jct,
    }
    return metrics, round_log(raw, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--profiles", type=Path)
    args = parser.parse_args()
    sim_config.sia_solver_verbose = False
    sim_config.sia_solver_num_threads = 1
    args.output.mkdir(parents=True, exist_ok=False)
    raw, native, sia, decision_ms, template = capture_sia()
    modes = ("A", "B", "C", "D")
    profiles = ResourceProfiles.from_manifest(args.profiles) if args.profiles else ResourceProfiles()
    cases = {"hardware_matched_only": profiles, "synthetic_smoke": synthetic_profiles(sia)}
    summary = {
        "sia_baseline": BASELINE, "design": "fixed first Sia allocation, all jobs arrive together",
        "nodes": {gpu: {"count": NODES[gpu], "gpus_per_node": WIDTH[gpu],
                        "aux_per_node": asdict(CAPACITIES[gpu])} for gpu in NODES},
        "workload": workload().to_dict(orient="records"),
        "shared_sia_allocation_sha256": hashlib.sha256(
            json.dumps(raw, sort_keys=True).encode()).hexdigest(),
        "shared_sia_capture_ms": decision_ms, "cases": {},
    }
    with (args.output / "decisions.jsonl").open("w", encoding="utf-8") as log:
        for label, table in cases.items():
            summary["cases"][label] = {}
            for mode in modes:
                metrics, decision = run_mode(mode, raw, native, sia, table, template)
                summary["cases"][label][mode] = metrics
                log.write(json.dumps({"case": label, "mode": mode,
                                      "synthetic_debug_only": label == "synthetic_smoke",
                                      **decision}) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
