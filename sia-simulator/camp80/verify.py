"""Verify the archived cohort, source tables, shared Allocation and node audits."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from .catalog import extract
from .inputs import ARRIVALS, RATIOS, SEEDS


def verify_run(path):
    run = json.loads(path.read_text(encoding="utf-8"))
    control = run["control"]
    assert len(run["jobs"]) == 80
    assert len({j["job_id"] for j in run["jobs"]}) == 80
    assert Counter(j["arrival_s"] for j in run["jobs"]) == dict.fromkeys(ARRIVALS, 20)
    expected = 4 if control == "no_gpu_colocation" else 1
    assert all(j["requested_gpu_count"] == expected for j in run["jobs"])
    source = path.with_name(f"{path.stem}.decisions.jsonl.gz")
    fixed = defaultdict(dict)
    accepted, rejected, rounds = 0, 0, 0
    capacities = {pressure: {(n["gpu_type"], n["node_index"]): n for n in p["node_capacities"]}
                  for pressure, p in run["pressures"].items()}
    assert set(capacities) == ({"P4"} if control else set(RATIOS))
    assert all(len(p) == 20 and sum(n["gpu_count"] for n in p.values()) == 80
               for p in capacities.values())
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            rounds += 1
            allocation = sha256(json.dumps(row["sia_allocation"], sort_keys=True).encode()).hexdigest()
            assert allocation == row["allocation_sha256"]
            if "rejected" in row:
                rejected += 1
                assert row["design"] == "closed"
                continue
            if row["design"] == "fixed":
                fixed[row["pressure"], row["time"]][row["arm"]] = allocation, row["configs"]
            nodes = capacities[row["pressure"]]
            occupancy = Counter()
            expected_quotas = set()
            for job, config in row["configs"].items():
                layout = row["placements"][job]
                assert len(layout) == config["gpu_count"]
                assert row["sia_allocation"][job][0] == config["gpu_type"]
                assert row["sia_allocation"][job][1][1] == config["gpu_count"]
                for location in layout:
                    key = tuple(location)
                    assert key[0] == config["gpu_type"]
                    occupancy[key] += 1
                    expected_quotas.add((job, key))
            assert all(occupancy[k] <= n["gpu_count"] for k, n in nodes.items())
            cpu, ram = Counter(), Counter()
            observed_quotas = set()
            for q in row["quotas"]:
                node = tuple(q["node"])
                observed_quotas.add((q["job"], node))
                assert q["cpu"] >= 0 and q["ram"] >= 0
                cpu[node] += q["cpu"]
                ram[node] += q["ram"]
            assert observed_quotas == expected_quotas and len(observed_quotas) == len(row["quotas"])
            for k, n in nodes.items():
                assert cpu[k] <= n["cpu_cores"] + 1e-8 and ram[k] <= n["ram_synergy_units"] + 1e-8
            kinds = {p["profile_mapping_mode"] for p in row["profile"].values()}
            assert kinds <= ({"synthetic_debug"} if control == "flat_response" else
                             {"fallback"} if control == "missing_profiles" else
                             {"shared_normalized_template"})
            for trial in row["pairing"]["node_trials"]:
                if not trial["selected"]:
                    continue
                accepted += 1
                assert trial["feasibility"] and trial["pair_relative_gain"] >= .02 - 1e-8
                assert trial["affected_goodput_after"] + 1e-8 >= trial["affected_goodput_before"]
                assert all(d >= -1e-8 for d in trial["other_jobs_goodput_change"].values())
                assert all(d >= -1e-8 for d in trial["pair_penalty_from_current_placement"].values())
    assert len(fixed) == 4 * len(capacities)
    for arms in fixed.values():
        assert set(arms) == set("ABCD") and all(x == arms["A"] for x in arms.values())
    for p in run["pressures"].values():
        assert all(len(p["closed"][arm]["job_jct_s"]) == 80 for arm in "ABCD")
    return run["workload"], run["seed"], control, rounds, accepted, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--synergy-root", type=Path)
    args = parser.parse_args()
    inputs = args.results.parent / "inputs"
    if not (inputs / "synergy_catalog.json").is_file():
        inputs = Path(__file__).resolve().parents[2] / "experiments" / "camp-v1.2" / "inputs"
    if args.synergy_root:
        stored = json.loads((inputs / "synergy_catalog.json").read_text(encoding="utf-8"))
        assert stored == extract(args.synergy_root), "archived JSON differs from the official Git blobs"
    checks = [verify_run(path) for path in sorted((args.results / "runs").glob("*.json"))]
    controls = {control for _, _, control, *_ in checks if control}
    assert controls == {"identical_response", "abundant", "flat_response", "no_gpu_colocation",
                        "missing_profiles"}
    assert {(w, s) for w, s, c, *_ in checks if c is None} == {
        (w, s) for w in ("W1", "W2") for s in SEEDS}
    print(json.dumps({"run_files": len(checks), "round_records": sum(r[3] for r in checks),
                      "accepted_node_pairs": sum(r[4] for r in checks),
                      "rejected_allocation_rounds": sum(r[5] for r in checks)}))


if __name__ == "__main__":
    main()
