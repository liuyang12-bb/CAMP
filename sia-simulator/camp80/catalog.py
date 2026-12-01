"""Extract exact literal tables from the pinned public Synergy artifact."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess


PIN = "1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c"
URL = "https://github.com/msr-fiddle/synergy"


def attribute(tree, name):
    assignments = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                           and t.value.id == "self" and t.attr == name for t in n.targets)]
    if len(assignments) != 1:
        return None
    value, = assignments
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "array":
        value, = value.args
    try:
        return ast.literal_eval(value)
    except (TypeError, ValueError):
        return None


def extract(repository):
    git = ["git", f"--git-dir={(repository / '.git').resolve()}"]
    files = subprocess.check_output([*git, "ls-tree", "-r", "--name-only", PIN,
                                     "simulator/models"], text=True).splitlines()
    hashes = {}

    def read(path):
        data = subprocess.check_output([*git, "show", f"{PIN}:{path}"])
        hashes[path] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8")

    job = ast.parse(read("simulator/jobs/job.py"))
    cpus = list(attribute(job, "cpu_val").values())
    rams = list(attribute(job, "mem_val").values())
    for path in ("simulator/jobs/model.py", "simulator/opt_algo/synergy_opt.py",
                 "simulator/configs/default_cluster.ini", "simulator/configs/cluster_6.ini",
                 "src/profiler/offline_profiler.py"):
        read(path)
    entries = {}
    for path in files:
        item = re.fullmatch(r"simulator/models/([a-z0-9]+)_(\d+)\.py", path)
        if not item:
            continue
        model, count = item.group(1), int(item.group(2))
        tree = ast.parse(read(path))
        grid = attribute(tree, "tput")
        aligned = (grid is not None and len(grid) == len(cpus)
                   and all(len(row) == len(rams) for row in grid))
        positive = aligned and all(value > 0 for row in grid for value in row)
        entries[f"{model}_{count}"] = {
            "model": model, "source_gpu_count": count, "path": path, "sha256": hashes[path],
            "source_batch": attribute(tree, "batch"),
            "cpu_axis_per_gpu": cpus if grid and len(grid) == len(cpus) else None,
            "ram_axis_per_gpu": rams if aligned else None,
            "matrix": grid,
            "reference_rate": grid[cpus.index(3)][rams.index(62.5)] if aligned else None,
            "usable_in_this_experiment": positive and count == 1,
            "scope": ("positive, aligned single-GPU V100 template" if positive and count == 1
                      else "archived only: GPU count, axis alignment, or nonpositive cells"),
        }
    return {"source": URL, "revision": PIN, "source_gpu_family": "V100",
            "scope": "per GPU", "ram_unit": "synergy_nominal", "reference_point": [3, 62.5],
            "method": "Synergy optimistic profiling; CPU sweep at full cache and modeled RAM response",
            "measurement_status": "published tables do not identify the measured/modeled status of each cell",
            "source_hashes": hashes, "templates": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_git", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    catalog = extract(args.source_git)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(catalog, stream, indent=2)
        stream.write("\n")
    print(f'{len(catalog["templates"])} tables, '
          f'{sum(e["usable_in_this_experiment"] for e in catalog["templates"].values())} usable')


if __name__ == "__main__":
    main()
