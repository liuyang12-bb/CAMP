"""Prespecified workloads and heterogeneous per-node CPU/RAM budgets."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random

from camp.model import CampConfig, GPUConfig, Resources, ZERO
from camp.resource_profile import make_profile
from camp.resource_sensitivity import classify_resource_sensitivity


NODE_COUNTS = {"aws": 7, "rtx": 7, "azure": 6}
GPU_FAMILIES = {"aws": "T4", "rtx": "RTX 2080 Ti", "azure": "V100"}
NODE_WIDTH = 4
JOBS = 80
ARRIVALS = (0, 120, 240, 360)
SEEDS = tuple(range(10))
STRATA = (0.75, 1.25, 1.05, 0.95, 1.15, 0.85, 1.0)
RAM_STRATA = (1.25, 0.75, 1.05, 0.95, 0.85, 1.15, 1.0)
RATIOS = {"P1": (1.0, 1.0), "P2": (.7, 1.0), "P3": (1.0, .7), "P4": (.85, .85)}
ANCHOR = Resources(6, 62.5)
TEMPLATE_APP = {
    "res18": "cifar10", "res50": "imagenet", "alexnet": "imagenet",
    "mobilenet": "imagenet", "shufflenet": "imagenet", "deepspeech": "deepspeech2",
    "m5": "deepspeech2", "bert": "bert", "transformer": "bert", "gnmt": "bert",
}
NATIVE_BATCH = {"cifar10": 128, "imagenet": 200, "deepspeech2": 320, "bert": 128}


@dataclass(frozen=True)
class WorkloadJob:
    job_id: str
    synergy_template: str
    application: str
    requested_gpu_count: int
    requested_batch_size: int
    arrival_s: int
    reference_work_s: int
    profile_mapping_mode: str = "shared_normalized_template"


def response(entry):
    return {Resources(c, r): rate
            for c, row in zip(entry["cpu_axis_per_gpu"], entry["matrix"])
            for r, rate in zip(entry["ram_axis_per_gpu"], row)}


def source_profile(catalog, template):
    entry = catalog["templates"][template]
    if not entry["usable_in_this_experiment"]:
        raise ValueError(f"incompatible source table {template}")
    matrix = response(entry)
    floor = Resources(min(q.cpu for q in matrix), min(q.ram for q in matrix))
    return make_profile(template, GPUConfig("source-v100", 1, entry["source_batch"], "dp"),
                        Resources(*catalog["reference_point"]), floor, matrix,
                        entry["path"], None, catalog["revision"],
                        quantity_scope="per_gpu", ram_unit=catalog["ram_unit"],
                        profile_kind="shared_normalized_template")


def anchor_classes(catalog):
    config = CampConfig(allow_simulation_profiles=True)
    return {name: classify_resource_sensitivity(source_profile(catalog, f"{name}_1"), config,
                                               baseline=ANCHOR).category.value
            for name in TEMPLATE_APP}


def workloads(catalog, seed):
    natural = random.Random(20261201).choices(tuple(TEMPLATE_APP), k=JOBS)
    random.Random(seed).shuffle(natural)
    rich = []
    rng = random.Random(2718 + seed)
    classes = anchor_classes(catalog)
    # Prespecified stratification by the official responses at the documented anchor.
    mixes = {"cpu-sensitive": (6, ("res18",)), "ram-sensitive": (6, ("m5",)),
             "dual-sensitive": (4, ("alexnet", "shufflenet")),
             "insensitive": (4, ("bert", "deepspeech", "transformer", "gnmt"))}
    for _ in ARRIVALS:
        wave = []
        for category, (quantity, choices) in mixes.items():
            if any(classes[name] != category for name in choices):
                raise ValueError(f"source matrix no longer matches its workload stratum {category}")
            wave.extend(choices[i % len(choices)] for i in range(quantity))
        rng.shuffle(wave)
        rich.extend(wave)
    all_jobs = {}
    for label, names in (("W1", natural), ("W2", rich)):
        rng = random.Random(seed + 314159)
        rows = []
        for i, source in enumerate(names):
            application = TEMPLATE_APP[source]
            rows.append(WorkloadJob(f"{application}-{i:02d}", f"{source}_1", application, 1,
                                    NATIVE_BATCH[application], ARRIVALS[i // 20],
                                    rng.randrange(340, 581, 20)))
        all_jobs[label] = rows
    return all_jobs


def demand(catalog, jobs):
    profiles = {job.synergy_template: source_profile(catalog, job.synergy_template) for job in jobs}
    return {name: sum((getattr(profiles[j.synergy_template], name) for j in jobs), ZERO)
            for name in ("minimum", "baseline", "optimal")}


def capacities(catalog, jobs, label):
    pressure_cpu, pressure_ram = RATIOS[label]
    ideal = demand(catalog, jobs)["optimal"]
    nodes = []
    for gpu, n in NODE_COUNTS.items():
        for index in range(n):
            # Nominal host budgets, not measurements. The first 6 and all 7
            # strata each have zero mean offset in both axes.
            cpu = max(4, round(ideal.cpu * pressure_cpu * STRATA[index] / 20))
            ram = max(math.ceil(20.83 * NODE_WIDTH),
                      round(ideal.ram * pressure_ram * RAM_STRATA[index] / 20))
            nodes.append({"gpu_type": gpu, "node_index": index, "gpu_count": NODE_WIDTH,
                          "cpu_cores": cpu, "ram_synergy_units": ram})
    return nodes


def write_inputs(directory):
    catalog = json.loads((directory / "synergy_catalog.json").read_text(encoding="utf-8"))
    rows = workloads(catalog, 0)
    for workload, jobs in rows.items():
        with (directory / f"{workload}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(asdict(jobs[0])))
            writer.writeheader()
            writer.writerows(map(asdict, jobs))
    for scenario, pressure in RATIOS.items():
        payload = {"scenario": scenario, "capacity_fraction_of_optimum": pressure,
                   "synthetic_node_capacities": True, "workloads": {}}
        for name, jobs in rows.items():
            node_rows = capacities(catalog, jobs, scenario)
            payload["workloads"][name] = {
                "node_capacities": node_rows,
                "source_demand_totals": {k: asdict(v) for k, v in demand(catalog, jobs).items()},
                "anchor_classes": dict(Counter(anchor_classes(catalog)[j.synergy_template[:-2]]
                                               for j in jobs)),
            }
        with (directory / f"{scenario}.json").open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_directory", type=Path)
    write_inputs(parser.parse_args().input_directory)


if __name__ == "__main__":
    main()
