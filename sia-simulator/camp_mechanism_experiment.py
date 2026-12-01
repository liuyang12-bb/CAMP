"""Synthetic node-level controls for CAMP admission. No hardware inference."""

import argparse
import json
from pathlib import Path

from camp import camp_schedule
from camp.matcher import ResourceComplementaryMatcher
from camp.model import CampConfig, ClusterState, GPUConfig, JobDecision, Node, Resources, SiaDecision
from camp.node_allocator import NodeLocalResourceAllocator, local_job
from camp.placement import ResourceAwarePlacer
from camp.resource_profile import ResourceProfiles, make_profile
from camp.resource_sensitivity import classify_resource_sensitivity
from camp.simulator import round_log


CPU, RAM, DUAL, LOW = (5, 1), (1, 5), (5, 5), (1, 1)
CASES = {
    "cpu_plus_ram": (CPU, RAM),
    "cpu_plus_insensitive": (CPU, LOW),
    "ram_plus_insensitive": (RAM, LOW),
    "dual_plus_insensitive": (DUAL, LOW),
    "cpu_plus_cpu": (CPU, CPU),
    "ram_plus_ram": (RAM, RAM),
    "three_with_insensitive": (CPU, RAM, LOW),
    "three_with_dual": (CPU, RAM, DUAL),
    "weighted_resident_regression": ((3, 2), (1, 2), (5, 2)),
}
NODE = ("synthetic", 0)
CONFIG = CampConfig(allow_simulation_profiles=True)


def scenario(name, targets):
    heavy = name == "weighted_resident_regression"
    names = ["a", "b", "0-resident" if heavy else "resident"][:len(targets)]
    state = ClusterState({NODE: Node(NODE, 4, Resources(8, 8))})
    jobs = {
        job: JobDecision(GPUConfig(NODE[0], 1, 64, "dp"), 1,
                         base_goodput=10 if job == "0-resident" else 1)
        for job in names
    }
    sia = SiaDecision(jobs, dict.fromkeys(jobs, (NODE,)))
    base, minimum = Resources(2, 2), Resources(1, 1)
    profiles = {}
    for job, (cpu, ram) in zip(names, targets):
        matrix = {Resources(c, r): min(1, c / cpu, r / ram)
                  for c in range(1, 9) for r in range(1, 9)}
        profiles[job] = make_profile(job, jobs[job].config, base, minimum, matrix,
                                     f"synthetic node case {name}", None, "v1.1",
                                     profile_kind="synthetic_debug")
    table = ResourceProfiles(profiles.values())
    before = camp_schedule(state, sia, table, CONFIG, mode="B")
    after = camp_schedule(state, sia, table, CONFIG, mode="D")
    raw = {job: (NODE[0], (1, 1)) for job in jobs}

    def rates(plan):
        return {job: local_job(state, sia, profiles, plan.sensitivities,
                               job, state.nodes[NODE], 1).goodput(plan.quotas[job, NODE])
                for job in jobs}

    old_rates, new_rates = rates(before), rates(after)
    # Evaluate the designated pair even if another greedy pair is chosen first.
    sensitivities = {j: classify_resource_sensitivity(p, CONFIG) for j, p in profiles.items()}
    placer = ResourceAwarePlacer(state, sia)
    matcher = ResourceComplementaryMatcher(state, sia, profiles, sensitivities, placer,
                                            NodeLocalResourceAllocator(CONFIG), CONFIG)
    offer, reason = matcher._trial(*names[:2])
    return {
        "scenario": name, "synthetic_debug_only": True, "target_pair": names[:2],
        "target_pair_admissible": offer is not None, "decision_reason": reason,
        "target_pair_trial": matcher.node_trials,
        "target_joint_goodput_before": sum(old_rates[j] for j in names[:2]),
        "target_joint_goodput_after": sum(new_rates[j] for j in names[:2]),
        "node_goodput_before": sum(old_rates.values()), "node_goodput_after": sum(new_rates.values()),
        "resident_goodput_change": {j: new_rates[j] - old_rates[j] for j in names[2:]},
        "job_goodput_before": old_rates, "job_goodput_after": new_rates,
        "before": round_log(raw, before), "after": round_log(raw, after),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = [scenario(name, targets) for name, targets in CASES.items()]
    weighted = cases[-1]
    assert not weighted["target_pair_admissible"]
    audited, = weighted["target_pair_trial"]
    assert audited["pair_gain"] > 0 and audited["node_goodput_after"] < audited["node_goodput_before"]
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(cases, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
