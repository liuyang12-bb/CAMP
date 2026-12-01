"""12-job CAMP ablations with pinned upstream Synergy simulator curves."""

import argparse
import ast
from collections import Counter, defaultdict
from configparser import ConfigParser
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import random
from statistics import mean
import subprocess
from time import perf_counter

import numpy as np

import simulator_config as sim_config
from camp import camp_schedule
from camp.model import (RAM_SYNERGY, CampConfig, ClusterState, GPUConfig, JobDecision,
                        Node, Resources, SiaDecision, resources_for_gpus)
from camp.node_allocator import local_job
from camp.oracle import discrete_oracle
from camp.resource_profile import ResourceProfiles, make_profile
from camp.simulator import round_log
from sia import SiaPolicy
from utils import JobInfo, NodeInfo


SYNERGY = "1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c"
POOL_COUNTS = {"v100-a": 2, "v100-b": 2}
WIDTH = 4
MODES = "ABCD"
SCENARIOS = {"default": "default_cluster.ini", "six_cores": "cluster_6.ini"}
MODEL_FAMILIES = ("res18", "mobilenet", "m5", "transformer", "res18", "alexnet",
                  "m5", "deepspeech", "mobilenet", "shufflenet", "transformer", "deepspeech")
NORMALIZED_WORK = 3600


@dataclass(frozen=True)
class SourceModel:
    name: str
    batch: int
    iteration_time: float
    matrix: dict
    path: str


class SynergyArtifact:
    def __init__(self, root, *, archived=False):
        self.git_dir = (root / ".git").resolve()
        self.archive = root if archived else None
        self.expected = {}
        if archived:
            manifest = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
            if manifest["synergy_commit"] != SYNERGY:
                raise ValueError("Synergy archive commit does not match the pinned experiment")
            self.expected = manifest["source_file_sha256"]
        self.digests = {}
        source = self.read("simulator/jobs/job.py")
        self.cpus = tuple(literal_attribute(source, "cpu_val").values())
        self.ram = tuple(literal_attribute(source, "mem_val").values())

    def read(self, path):
        raw = ((self.archive / path).read_bytes() if self.archive else subprocess.check_output(
            ["git", f"--git-dir={self.git_dir}", "show", f"{SYNERGY}:{path}"]))
        self.digests[path] = hashlib.sha256(raw).hexdigest()
        if self.archive and self.digests[path] != self.expected.get(path):
            raise ValueError(f"Synergy archive hash mismatch for {path}")
        return raw.decode("utf-8")

    def model(self, name):
        path = f"simulator/models/{name}_1.py"
        source = self.read(path)
        cells = literal_attribute(source, "tput", numpy_array=True)
        if len(cells) != len(self.cpus) or any(len(row) != len(self.ram) for row in cells):
            raise ValueError(f"unexpected matrix shape in {path}")
        matrix = {
            Resources(cpu, ram): rate for cpu, row in zip(self.cpus, cells)
            for ram, rate in zip(self.ram, row)
        }
        return SourceModel(name, literal_attribute(source, "batch"),
                           literal_attribute(source, "iter_time_base"), matrix, path)

    def proportional(self, config):
        parser = ConfigParser()
        parser.read_string(self.read(f"simulator/configs/{config}"))
        source_gpus = parser.getint("CLUSTER", "gpus_per_server")
        return Resources(parser.getfloat("CLUSTER", "cpus_per_server") / source_gpus,
                         parser.getfloat("CLUSTER", "dram_per_server") / source_gpus)


def literal_attribute(source, name, *, numpy_array=False):
    """Extract one literal from an upstream source file without importing it."""
    values = [n.value for n in ast.walk(ast.parse(source))
              if isinstance(n, ast.Assign) and any(
                  isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                  and t.value.id == "self" and t.attr == name
                  for t in n.targets)]
    if len(values) != 1:
        raise ValueError(f"expected one assignment for {name}")
    value, = values
    if numpy_array:
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr == "array"):
            raise ValueError("expected upstream np.array literal")
        value, = value.args
    return ast.literal_eval(value)


class RecordingSia(SiaPolicy):
    def finalize_placements(self, job_allocs, job_placements, jobs):
        self.captured = job_allocs
        return job_placements


def workload(models, seed, count=len(MODEL_FAMILIES)):
    names = [MODEL_FAMILIES[i % len(MODEL_FAMILIES)] for i in range(count)]
    random.Random(seed).shuffle(names)
    return {f"job-{index:02d}": models[name] for index, name in enumerate(names)}


def sia_allocation(cohort, baseline, pool_counts=None):
    pool_counts = pool_counts or POOL_COUNTS
    policy = RecordingSia(p_fairness=-0.5)
    policy.populate_valid_configs(pool_counts, dict.fromkeys(pool_counts, WIDTH), pool_counts)
    state = ClusterState({
        (pool, i): Node((pool, i), WIDTH, resources_for_gpus(baseline, WIDTH), RAM_SYNERGY)
        for pool, count in pool_counts.items() for i in range(count)
    })
    gpu_resource = {"nvidia.com/gpu": 1}
    infos = {}
    for job, model in cohort.items():
        infos[job] = JobInfo(gpu_resource, None, 0, 0, dict.fromkeys(pool_counts, 0),
                            dict.fromkeys(pool_counts, 1), category="rigid")
        infos[job].scaling_underway = False
        infos[job].num_restarts = 0
        infos[job].age = 0
        infos[job].cluster_throughput_ratios = dict.fromkeys(
            pool_counts, model.matrix[baseline] / model.iteration_time)
    nodes = {pool: {i: NodeInfo({"nvidia.com/gpu": WIDTH}, False) for i in range(count)}
             for pool, count in pool_counts.items()}
    proposed = policy.optimize(infos, nodes, {})
    raw = policy.captured
    if set(raw) != set(cohort) or any(v is None for v in raw.values()):
        raise RuntimeError("the cohort must fit in the shared Sia allocation")
    jobs = {
        job: JobDecision(GPUConfig(pool, count, model.batch, "dp"),
                         logical, category="rigid", base_goodput=model.matrix[baseline])
        for job, model in cohort.items() for pool, (logical, count) in (raw[job],)
    }
    placement = {job: tuple((pool, int(n)) for n in indices)
                 for job, (pool, indices) in proposed.items()}
    return raw, SiaDecision(jobs, placement), state


def build_profiles(cohort, sia, baseline):
    profiles = {}
    for job, model in cohort.items():
        minimum = Resources(min(q.cpu for q in model.matrix), min(q.ram for q in model.matrix))
        profiles[job] = make_profile(
            job, sia.jobs[job].config, baseline, minimum, model.matrix,
            f"Synergy fixed-source simulation: {model.path}", None, SYNERGY,
            quantity_scope="per_gpu", ram_unit=RAM_SYNERGY, profile_kind="official_template",
        )
    return profiles


def evaluate(mode, state, sia, raw, profiles, config=None):
    config = config or CampConfig(allow_simulation_profiles=True)
    start = perf_counter()
    result = camp_schedule(state, sia, ResourceProfiles(profiles.values()), config, mode=mode)
    elapsed_ms = (perf_counter() - start) * 1000
    if result.configs != {j: d.config for j, d in sia.jobs.items()}:
        raise RuntimeError("ablation altered the shared Sia configuration")
    groups = defaultdict(list)
    rates = {}
    for job, placement in result.placement.placements.items():
        node, = placement
        item = local_job(state, sia, profiles, result.sensitivities, job, state.nodes[node], 1)
        groups[node].append(item)
        rates[job] = item.goodput(result.quotas[job, node])
    if any(rate < sia.jobs[j].base_goodput - 1e-8 for j, rate in rates.items()):
        raise RuntimeError("a job fell below its proportional reference")
    oracle = {str(node): discrete_oracle(items, state.nodes[node].capacity,
                                        preserve_proportional=True)
              for node, items in groups.items()}
    if sum(rates.values()) > sum(oracle.values()) + 1e-8:
        raise RuntimeError("realized quota outcome exceeded its discrete oracle")
    jcts = {j: NORMALIZED_WORK / rate for j, rate in rates.items()}
    diagnostics = round_log(raw, result)
    makespan = max(jcts.values())
    node_totals = {}
    for node, details in state.nodes.items():
        entries = groups[node]
        cpu = sum(result.quotas[item.job, node].cpu for item in entries)
        ram = sum(result.quotas[item.job, node].ram for item in entries)
        node_totals[str(node)] = {
            "cpu": cpu, "ram": ram, "gpus": len(entries),
            "cpu_utilization": cpu / details.capacity.cpu,
            "ram_utilization": ram / details.capacity.ram,
        }
    gpu_seconds = sum(n.gpus for n in state.nodes.values()) * makespan
    metrics = {
        "normalized_throughput_sum": sum(rates.values()),
        "mean_simulated_jct_s": mean(jcts.values()),
        "p95_simulated_jct_s": float(np.percentile(list(jcts.values()), 95)),
        "p99_simulated_jct_s": float(np.percentile(list(jcts.values()), 99)),
        "makespan_simulated_s": makespan,
        "gpu_idle_simulated_seconds": gpu_seconds - sum(jcts.values()),
        "gpu_utilization": sum(jcts.values()) / gpu_seconds,
        "node_totals": node_totals,
        "placement_oracle": sum(oracle.values()),
        "placement_oracle_by_node": oracle,
        "oracle_gap_fraction": max(0.0, 1 - sum(rates.values()) / sum(oracle.values())),
        "pairs": len(result.pairing.pairs),
        "pair_success_rate": result.pairing.diagnostics.success_rate,
        "pair_gains": [p.gain for p in result.pairing.pairs],
        "pair_relative_gains": [p.relative_gain for p in result.pairing.pairs],
        "rollback_count": len(result.diagnostics["rollback"]),
        "node_checks": result.pairing.diagnostics.node_checks,
        "marginal_updates": result.diagnostics["marginal_updates"],
        "marginal_checks": result.diagnostics["marginal_checks"],
        "peak_marginal_candidates": result.diagnostics["peak_marginal_candidates"],
        "timing_ms": result.diagnostics["timing"],
        "changed_initial_nodes": sum(
            p != sia.native[j] for j, p in result.placement.placements.items()),
        "categories": dict(Counter(s.category.value for s in result.sensitivities.values())),
        "schedule_ms": elapsed_ms,
        "job_rates": rates,
        "job_simulated_jct_s": jcts,
    }
    return metrics, diagnostics


def deltas(modes):
    a, b, c, d = (modes[mode] for mode in MODES)
    tput, oracle, jct = "normalized_throughput_sum", "placement_oracle", "mean_simulated_jct_s"
    return {
        "node_optimization_B_vs_A_tput_pct": 100 * (b[tput] / a[tput] - 1),
        "node_optimization_D_vs_C_tput_pct": 100 * (d[tput] / c[tput] - 1),
        "full_D_vs_B_tput_pct": 100 * (d[tput] / b[tput] - 1),
        "full_D_vs_A_jct_reduction_pct": 100 * (1 - d[jct] / a[jct]),
        "full_D_vs_B_jct_reduction_pct": 100 * (1 - d[jct] / b[jct]),
        "placement_oracle_C_vs_A_tput_pct": 100 * (c[oracle] / a[oracle] - 1),
    }


def summarize_comparisons(runs):
    summary = {}
    for key in runs[0]["deltas"]:
        values = [run["deltas"][key] for run in runs]
        summary[key] = {
            "mean": mean(values), "min": min(values), "max": max(values),
            "positive": sum(value > 1e-8 for value in values),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--synergy-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    sim_config.sia_solver_verbose = False
    sim_config.sia_solver_num_threads = 1
    artifact = SynergyArtifact(args.synergy_root)
    models = {name: artifact.model(name) for name in sorted(set(MODEL_FAMILIES))}
    baselines = {name: artifact.proportional(path) for name, path in SCENARIOS.items()}
    summary = {
        "synergy_commit": SYNERGY, "source_file_sha256": artifact.digests,
        "simulation": {
            "gpu_family": "V100", "same_family_partitions": POOL_COUNTS,
            "profile_source": "official_synergy_artifact",
            "hardware_validation": "unvalidated_for_target_cluster",
            "gpus_per_node": WIDTH, "normalized_work_per_job": NORMALIZED_WORK,
            "source_dram_units": "Synergy simulator's nominal memory quota units",
            "workload_models": MODEL_FAMILIES, "seeds": list(range(args.seeds)),
        },
        "scenarios": {},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "decisions.jsonl").open("w", encoding="utf-8") as log:
        for name, baseline in baselines.items():
            runs = []
            for seed in range(args.seeds):
                cohort = workload(models, seed)
                with redirect_stdout(io.StringIO()):
                    raw, sia, state = sia_allocation(cohort, baseline)
                tag = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()
                profiles = build_profiles(cohort, sia, baseline)
                modes = {}
                for mode in MODES:
                    modes[mode], decision = evaluate(mode, state, sia, raw, profiles)
                    log.write(json.dumps({"scenario": name, "seed": seed, "mode": mode,
                                          "shared_allocation_sha256": tag, **decision}) + "\n")
                runs.append({"seed": seed, "models": {j: m.name for j, m in cohort.items()},
                             "allocation_sha256": tag, "modes": modes, "deltas": deltas(modes)})
            summary["scenarios"][name] = {
                "proportional_per_gpu": asdict(baseline), "runs": runs,
                "paired_comparisons": summarize_comparisons(runs),
            }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
