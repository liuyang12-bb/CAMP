"""CAMP v1.1 scenarios, allocator ablations, negative controls and scheduling cost."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, pstdev

import simulator_config as sim_config
from camp import camp_schedule
from camp.model import CampConfig, Resources
from camp.resource_profile import ResourceProfiles
from camp_synergy_experiment import (
    MODEL_FAMILIES, SCENARIOS, SYNERGY, SynergyArtifact, build_profiles, evaluate,
    sia_allocation, workload,
)


ARCHIVE = Path(__file__).resolve().parents[1] / "experiments" / "camp-v1.1" / "synergy-source"
CONFIG = CampConfig(allow_simulation_profiles=True)
# Mode, pairing implementation, local allocator.
ARMS = {
    "A": ("A", "v1.1", "v1"), "B": ("B", "v1.1", "v1"),
    "C": ("C", "v1.1", "v1"), "D": ("D", "v1", "v1"),
    "R": ("D", "v1.1", "v1"), "E": ("D", "v1.1", "v2"),
    "B2": ("B", "v1.1", "v2"),
}


def stats(values):
    return {"mean": mean(values), "min": min(values), "max": max(values),
            "stddev": pstdev(values), "n": len(values)}


def compare(arms):
    a, b, c, d, r, e, b2 = (arms[k] for k in ("A", "B", "C", "D", "R", "E", "B2"))
    goodput = "normalized_throughput_sum"
    oracle = "placement_oracle"
    jct = "mean_simulated_jct_s"
    return {
        "allocation_B_vs_A_goodput_pct": 100 * (b[goodput] / a[goodput] - 1),
        "placement_C_vs_A_oracle_pct": 100 * (c[oracle] / a[oracle] - 1),
        "full_legacy_D_vs_B_goodput_pct": 100 * (d[goodput] / b[goodput] - 1),
        "fixed_matcher_R_vs_B_goodput_pct": 100 * (r[goodput] / b[goodput] - 1),
        "fixed_matcher_R_vs_D_goodput_pct": 100 * (r[goodput] / d[goodput] - 1),
        "allocator_E_vs_R_goodput_pct": 100 * (e[goodput] / r[goodput] - 1),
        "allocator_same_native_B2_vs_B_goodput_pct": 100 * (b2[goodput] / b[goodput] - 1),
        "allocator_same_native_B2_vs_B_jct_reduction_pct": 100 * (1 - b2[jct] / b[jct]),
        "full_E_vs_B_goodput_pct": 100 * (e[goodput] / b[goodput] - 1),
        "placement_same_allocator_E_vs_B2_goodput_pct": 100 * (e[goodput] / b2[goodput] - 1),
    }


def summarize_runs(runs):
    summary = {}
    for method in ARMS:
        rows = [run["arms"][method] for run in runs]
        numeric = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
        summary[method] = {key: stats([row[key] for row in rows]) for key in numeric}
        summary[method]["timing_ms"] = {key: stats([row["timing_ms"][key] for row in rows])
                                       for key in rows[0]["timing_ms"]}
        gains = [gain for row in rows for gain in row["pair_relative_gains"]]
        summary[method]["pair_relative_gains"] = stats(gains) if gains else None
    comparisons = {}
    for key in runs[0]["comparisons"]:
        values = [run["comparisons"][key] for run in runs]
        comparisons[key] = {**stats(values), "positive": sum(v > 1e-8 for v in values),
                            "negative": sum(v < -1e-8 for v in values)}
    return {"arms": summary, "comparisons": comparisons}


def capture(cohort, baseline, counts=None):
    with redirect_stdout(io.StringIO()):
        raw, sia, state = sia_allocation(cohort, baseline, counts)
    digest = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()
    return raw, sia, state, digest


def run_scenario(name, baseline, models, seeds, log, *, synthetic=False):
    runs = []
    for seed in seeds:
        cohort = workload(models, seed)
        raw, sia, state, digest = capture(cohort, baseline)
        profiles = build_profiles(cohort, sia, baseline)
        if synthetic:
            profiles = {j: replace(p, profile_kind="synthetic_debug",
                                   profile_source=f"synthetic negative control {name}")
                        for j, p in profiles.items()}
        arms = {}
        for label, (mode, matcher, allocator) in ARMS.items():
            config = replace(CONFIG, pairing_version=matcher, local_allocator=allocator)
            arms[label], decision = evaluate(mode, state, sia, raw, profiles, config)
            log.write(json.dumps({"scenario": name, "seed": seed, "arm": label,
                                  "synthetic_debug_only": synthetic, "allocation_sha256": digest,
                                  **decision}) + "\n")
        runs.append({"seed": seed, "allocation_sha256": digest,
                     "model_by_job": {j: model.name for j, model in cohort.items()},
                     "arms": arms, "comparisons": compare(arms)})
    return {"per_gpu": asdict(baseline), "runs": runs, "statistics": summarize_runs(runs)}


def threshold_sweep(models, baseline, seeds, log):
    trials = defaultdict(list)
    for seed in seeds:
        cohort = workload(models, seed)
        raw, sia, state, digest = capture(cohort, baseline)
        profiles = build_profiles(cohort, sia, baseline)
        for threshold in (0.01, 0.02, 0.05):
            config = replace(CONFIG, min_pair_gain=threshold)
            metrics, decision = evaluate("D", state, sia, raw, profiles, config)
            label = str(threshold)
            trials[label].append({"seed": seed, "allocation_sha256": digest, **metrics})
            log.write(json.dumps({"scenario": "S3_threshold", "seed": seed, "arm": "R",
                                  "min_pair_gain": threshold, "allocation_sha256": digest,
                                  **decision}) + "\n")
    return {threshold: {"runs": rows, "statistics": {
        key: stats([row[key] for row in rows])
        for key in ("pairs", "changed_initial_nodes", "normalized_throughput_sum",
                    "mean_simulated_jct_s", "schedule_ms")
    }} for threshold, rows in trials.items()}


def controls(models, default, maximum, seeds, log):
    shared = models["res18"]
    identical = {name: shared for name in models}
    flat = {name: replace(shared, name=name, matrix={default: 1.0}) for name in models}
    results = {
        "identical_response": run_scenario("identical_response", default, identical, seeds, log,
                                           synthetic=True),
        "saturated_capacity": run_scenario("saturated_capacity", maximum, models, seeds, log),
        "flat_response": run_scenario("flat_response", default, flat, seeds, log, synthetic=True),
    }
    for test in results.values():
        for run in test["runs"]:
            assert all(run["arms"][arm]["pairs"] == 0 for arm in ARMS)
            assert abs(run["comparisons"]["placement_C_vs_A_oracle_pct"]) < 1e-8
    return results


def decision_cost(models, baseline, seeds):
    output = {}
    for count, nodes_per_pool in ((12, 2), (40, 6)):
        runs = []
        for seed in seeds:
            cohort = workload(models, seed, count)
            _, sia, state, digest = capture(
                cohort, baseline, {"v100-a": nodes_per_pool, "v100-b": nodes_per_pool})
            profiles = ResourceProfiles(build_profiles(cohort, sia, baseline).values())
            modes = {}
            for label in ("R", "E"):
                mode, matcher, allocator = ARMS[label]
                config = replace(CONFIG, pairing_version=matcher, local_allocator=allocator)
                plan = camp_schedule(state, sia, profiles, config, mode=mode)
                modes[label] = {**plan.diagnostics["timing"],
                                "pair_candidates": plan.pairing.diagnostics.candidate_checks,
                                "node_checks": plan.pairing.diagnostics.node_checks,
                                "marginal_updates": plan.diagnostics["marginal_updates"],
                                "marginal_checks": plan.diagnostics["marginal_checks"],
                                "peak_marginal_candidates": plan.diagnostics["peak_marginal_candidates"]}
            runs.append({"seed": seed, "allocation_sha256": digest, "arms": modes})
        aggregate = {m: {k: stats([run["arms"][m][k] for run in runs])
                         for k in runs[0]["arms"][m]} for m in ("R", "E")}
        output[str(count)] = {"node_count": nodes_per_pool * 2, "runs": runs, "statistics": aggregate}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--synergy-root", type=Path)
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    sim_config.sia_solver_verbose = False
    sim_config.sia_solver_num_threads = 1
    artifact = SynergyArtifact(args.synergy_root or ARCHIVE, archived=args.synergy_root is None)
    models = {name: artifact.model(name) for name in sorted(set(MODEL_FAMILIES))}
    default = artifact.proportional(SCENARIOS["default"])
    cpu_rich = artifact.proportional(SCENARIOS["six_cores"])
    ample_ram = min(ram for ram in artifact.ram if ram > default.ram)
    ample = Resources(max(artifact.cpus), max(artifact.ram))
    scenarios = {"S1": Resources(default.cpu, ample_ram), "S2": cpu_rich, "S3": default}
    seeds = list(range(args.seeds))
    summary = {"synergy_commit": SYNERGY, "source_file_sha256": artifact.digests,
               "gpu_family": "V100", "profile_source": "official_synergy_artifact",
               "hardware_validation": "unvalidated_for_target_cluster", "seeds": seeds,
               "arms": ARMS, "limits": asdict(CONFIG), "scenarios": {}}
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "decisions.jsonl").open("w", encoding="utf-8") as log:
        for name, baseline in scenarios.items():
            summary["scenarios"][name] = run_scenario(name, baseline, models, seeds, log)
        summary["threshold_sweep"] = threshold_sweep(models, default, seeds, log)
        summary["negative_controls"] = controls(models, default, ample, seeds, log)
        summary["scheduling_cost"] = decision_cost(models, default, seeds)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
