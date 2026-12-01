"""Run and summarize the prespecified 80-GPU 80-job experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
from statistics import mean, pstdev

import simulator_config as sim_config

from .engine import SharedProfiles, closed, fixed, fixed_inputs, make_nodes, model
from .inputs import RATIOS, SEEDS, workloads


INPUTS = Path(__file__).resolve().parents[2] / "experiments" / "camp-v1.2" / "inputs"
ARMS = ("A", "B", "C", "D")
CONTROLS = ("identical_response", "abundant", "flat_response", "no_gpu_colocation", "missing_profiles")


def load_inputs(path):
    catalog = json.loads((path / "synergy_catalog.json").read_text(encoding="utf-8"))
    configs = {key: json.loads((path / f"{key}.json").read_text(encoding="utf-8"))
               for key in RATIOS}
    return catalog, configs


def scenario_run(inputs, output, name, seed, control=None):
    sim_config.sia_solver_verbose = False
    sim_config.sia_solver_num_threads = 1
    catalog, configs = load_inputs(inputs)
    jobs = workloads(catalog, seed)[name]
    if control == "no_gpu_colocation":
        jobs = [replace(j, requested_gpu_count=4) for j in jobs]
    elif control == "flat_response":
        jobs = [replace(j, profile_mapping_mode="synthetic_debug") for j in jobs]
    elif control == "missing_profiles":
        jobs = [replace(j, profile_mapping_mode="fallback") for j in jobs]
    profiles = SharedProfiles(jobs, catalog, control)
    for j in jobs:
        model(j.application, j.requested_gpu_count, j.requested_batch_size)
    frozen = fixed_inputs(jobs)
    label = control or f"{name}-seed{seed:02d}"
    output.mkdir(parents=True, exist_ok=True)
    result = {"workload": name, "seed": seed, "control": control,
              "synthetic_debug_only": control == "flat_response",
              "jobs": list(map(asdict, jobs)), "pressures": {}}
    with gzip.open(output / f"{label}.decisions.jsonl.gz", "xt", encoding="utf-8") as log:
        for pressure in (("P4",) if control else tuple(configs)):
            node_rows = configs[pressure]["workloads"][name]["node_capacities"]
            if control == "abundant":
                node_rows = [{**n, "cpu_cores": 96, "ram_synergy_units": 1000} for n in node_rows]
            elif control == "identical_response":
                # A common baseline makes all demand vectors identical, isolating
                # template complementarity from the different host budgets.
                node_rows = [{**n, "cpu_cores": 12, "ram_synergy_units": 250} for n in node_rows]
            physical = make_nodes(node_rows)
            scenarios = {}
            for design in ("fixed", "closed"):
                arms = {}
                for arm in ARMS:
                    def emit(row):
                        log.write(json.dumps({"pressure": pressure, "arm": arm,
                                              "design": design, "seed": seed, **row},
                                             separators=(",", ":")) + "\n")

                    arms[arm] = (fixed(physical, frozen, profiles, arm, emit) if design == "fixed"
                                 else closed(physical, jobs, profiles, arm, emit))
                scenarios[design] = arms
            result["pressures"][pressure] = {"node_capacities": node_rows, **scenarios}
    if control:
        check_control(result["pressures"]["P4"], control)
    with (output / f"{label}.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")
    return label


def check_control(p4, control):
    for design in ("fixed", "closed"):
        arms = p4[design]
        assert all(arms[m]["pair_count"] == 0 for m in ARMS), (control, design)
        if control in {"abundant", "flat_response", "missing_profiles"} and design == "fixed":
            for arm in ARMS[1:]:
                assert abs(arms[arm]["aggregate_goodput"] - arms["A"]["aggregate_goodput"]) < 1e-7
        if control == "missing_profiles":
            assert all(arms[m]["profile_count"] == 0 for m in ARMS)


def run_task(task):
    return scenario_run(*task)


def stats(values):
    return {"mean": mean(values), "stddev": pstdev(values), "min": min(values),
            "max": max(values), "n": len(values)}


def describe(root):
    rows = [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((root / "runs").glob("*.json"))]
    controls = {r["control"]: r["pressures"]["P4"] for r in rows if r["control"]}
    main = [r for r in rows if not r["control"]]
    summary = {}
    table = []
    for workload in ("W1", "W2"):
        by_workload = [r for r in main if r["workload"] == workload]
        summary[workload] = {}
        for pressure in RATIOS:
            cell = summary[workload][pressure] = {}
            for design in ("fixed", "closed"):
                states = [r["pressures"][pressure][design] for r in by_workload]
                arms = cell[design] = {}
                for arm in ARMS:
                    items = [s[arm] for s in states]
                    scalars = [k for k, v in items[0].items() if isinstance(v, (int, float))]
                    arms[arm] = {}
                    for key in scalars:
                        metrics = stats([s[key] for s in items])
                        arms[arm][key] = metrics
                        table.append({"workload": workload, "pressure": pressure, "design": design,
                                      "method": arm, "metric": key, **metrics})
                comparisons = arms["paired_comparisons"] = {}
                for first, ref, key in (("B", "A", "aggregate_goodput"),
                                        ("C", "A", "aggregate_goodput"),
                                        ("D", "C", "aggregate_goodput"),
                                        ("D", "B", "aggregate_goodput"),
                                        ("C", "A", "oracle_goodput"),
                                        ("D", "B", "oracle_goodput"),
                                        ("D", "B", "mean_jct_s"),
                                        ("D", "B", "makespan_s")):
                    if key not in states[0][first]:
                        continue
                    diffs = [100 * (s[first][key] / s[ref][key] - 1) for s in states]
                    record = {**stats(diffs), "positive": sum(v > 1e-8 for v in diffs),
                              "negative": sum(v < -1e-8 for v in diffs)}
                    comparisons[f"{first}_vs_{ref}_{key}_pct"] = record
                    table.append({"workload": workload, "pressure": pressure, "design": design,
                                  "method": f"{first}_vs_{ref}", "metric": f"{key}_pct", **record})
    control_statistics = {}
    for control, case in controls.items():
        control_statistics[control] = {}
        for design in ("fixed", "closed"):
            control_statistics[control][design] = {}
            for arm, values in case[design].items():
                metrics = {key: stats([v]) for key, v in values.items()
                           if isinstance(v, (int, float))}
                control_statistics[control][design][arm] = metrics
                for key, record in metrics.items():
                    table.append({"workload": control, "pressure": "control", "design": design,
                                  "method": arm, "metric": key, **record})
    payload = {"seeds": sorted({r["seed"] for r in main}), "summary": summary,
               "controls": controls, "control_statistics": control_statistics,
               "raw_per_seed_directory": "runs"}
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*table[0], "positive", "negative"])
        writer.writeheader()
        writer.writerows(table)
    return payload


def validate_precheck(root):
    opportunity = []
    for label in ("W1", "W2"):
        run = json.loads((root / "runs" / f"{label}-seed00.json").read_text(encoding="utf-8"))
        for pressure, arms in run["pressures"].items():
            snapshots = arms["fixed"]["D"]["snapshots"]
            if not any(r["jobs_with_heterogeneous_options"] > 0 for r in snapshots[:-1]):
                raise RuntimeError(f"{label} {pressure} has no actionable heterogeneous nodes")
            opportunity.append({"workload": label, "pressure": pressure,
                                "multi_node_jobs": max(s["jobs_with_heterogeneous_options"] for s in snapshots),
                                "candidate_jobs": max(s["jobs_with_compatible_candidates"] for s in snapshots),
                                "nodes_passing_pair_audit": sum(s["pair_nodes_passed"] for s in snapshots),
                                "max_observed_camp_ms": max(s["camp_ms"] for s in snapshots)})
    if not any(p["workload"] == "W2" and p["nodes_passing_pair_audit"] for p in opportunity):
        raise RuntimeError("W2 had no audited complementarity in its precheck")
    (root / "precheck.json").write_text(json.dumps(opportunity, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--precheck", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--with-controls", action="store_true")
    selection.add_argument("--append-controls", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.append_controls:
        if args.precheck or not (args.output / "summary.json").is_file():
            parser.error("--append-controls requires a completed formal experiment")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    seeds = (0,) if args.precheck else SEEDS
    runs = args.output / "runs"
    tasks = ([] if args.append_controls else
             [(args.inputs, runs, w, seed) for w in ("W1", "W2") for seed in seeds])
    if args.with_controls or args.append_controls:
        tasks.extend((args.inputs, runs, "W2", 0, control) for control in CONTROLS)
    if args.workers == 1:
        for task in tasks:
            print(f"Completed {run_task(task)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for label in executor.map(run_task, tasks):
                print(f"Completed {label}", flush=True)
    if args.precheck:
        validate_precheck(args.output)
    describe(args.output)


if __name__ == "__main__":
    main()
