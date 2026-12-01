"""Compare original Sia and CAMP with an unprofiled prefix of an upstream trace."""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

import simulator_config as cfg
from camp.model import AllocationError, Resources
from camp.resource_profile import ResourceProfiles
from camp.simulator import CampCluster, CampPolicy, effective_batch, round_log
from camp_synergy_experiment import RecordingSia
from cluster import Cluster


TRACE = Path("workloads/saturn/workload-1.csv")
NODE_COUNTS = {"aws": 2, "rtx": 2}
INTERVAL = 600


def numpy_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported audit JSON value {type(value)}")


def setup(workload, mode=None):
    options = {gpu: cfg.cluster_ngpus_per_node[gpu] for gpu in NODE_COUNTS}
    maximum = {gpu: cfg.cluster_max_physical_nnodes[gpu] for gpu in NODE_COUNTS}
    policy = (CampPolicy if mode else RecordingSia)(p_fairness=-0.5)
    policy.populate_valid_configs(NODE_COUNTS, options, maximum)
    if not mode:
        return Cluster(workload, policy, NODE_COUNTS, options, maximum)
    capacities = {gpu: Resources(3 * width, 4 * width) for gpu, width in options.items()}
    return CampCluster(workload, policy, NODE_COUNTS, options, maximum, capacities=capacities,
                       profiles=ResourceProfiles(), mode=mode)


def trace_state(cluster):
    return {j.name: {"gpus": int(sum(j.placement)), "gpu_type": j.current_cluster,
                     "batch": effective_batch(j), "progress": float(j.progress),
                     "epoch": j.epoch, "completion": j.completion_time,
                     "restarts": j.num_restarts}
            for j in cluster.jobs}


def run(workload, mode, log):
    native, camp = setup(workload), setup(workload, mode)
    checked, active = 0, 0
    while not native.all_complete() and native.current_time < 1_000_000:
        native.step(INTERVAL)
        previous_placements, previous_quotas = camp.allocations, camp.camp_quotas
        try:
            camp.step(INTERVAL)
        except AllocationError as error:
            assert camp.allocations is previous_placements and camp.camp_quotas is previous_quotas
            log.write(json.dumps({"mode": mode, "timestamp": float(native.current_time),
                                  "rejection": str(error), "previous_placements": previous_placements,
                                  "native_allocation": native.policy.captured},
                                 default=numpy_scalar) + "\n")
            return {"rounds": checked, "error": str(error), "rejected_at": native.current_time,
                    "previous_placement_and_quota_preserved": True}
        nstate, cstate = trace_state(native), trace_state(camp)
        captured = None
        if camp.camp_rounds and camp.camp_rounds[-1][0] == camp.current_time:
            _, raw, _, result = camp.camp_rounds[-1]
            captured = round_log(raw, result)
            active += 1
            assert raw == native.policy.captured, "Sia GPU Allocation changed"
            assert all(s.category.value == "unknown" for s in result.sensitivities.values())
        log.write(json.dumps({"mode": mode, "timestamp": float(native.current_time),
                              "native": nstate, "camp": cstate, "decision": captured},
                             default=numpy_scalar) + "\n")
        if nstate != cstate:
            differences = [j for j in nstate if nstate[j] != cstate[j]]
            return {"rounds": checked, "mismatch_at": native.current_time, "jobs": differences}
        checked += 1
    if not native.all_complete() or native.get_jcts() != camp.get_jcts():
        raise RuntimeError("upstream Sia and CAMP must finish with equal JCT")
    return {"rounds": checked, "solver_rounds": active, "completed": len(native.get_jcts()),
            "jct_s": native.get_jcts(), "exact_profiles": 0, "matched": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg.sia_solver_verbose = False
    cfg.sia_solver_num_threads = 1
    workload = pd.read_csv(TRACE).head(12)
    summary = {"trace": str(TRACE.as_posix()), "trace_sha256": hashlib.sha256(TRACE.read_bytes()).hexdigest(),
               "source_rows": workload.to_dict(orient="records"), "interval_s": INTERVAL,
               "modes": {}, "purpose": "original Sia regression with proportional fallback"}
    with (args.output / "rounds.jsonl").open("w", encoding="utf-8") as log:
        for mode in ("A", "D"):
            with redirect_stdout(io.StringIO()):
                summary["modes"][mode] = run(workload, mode, log)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=numpy_scalar)
                                              + "\n", encoding="utf-8")
    if not summary["modes"]["A"].get("matched"):
        raise RuntimeError("the native-placement fallback regression failed")


if __name__ == "__main__":
    main()
