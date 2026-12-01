import collections
import json
from pathlib import Path
import unittest

from camp import camp_schedule
from camp.model import (RAM_SYNERGY, CampConfig, ClusterState, GPUConfig, JobDecision,
                        Node, Resources, SiaDecision)
from camp.oracle import discrete_oracle
from camp.node_allocator import LocalJob
from camp.resource_profile import ResourceProfiles, make_profile
from camp.resource_sensitivity import Sensitivity
from camp80.engine import make_nodes, model
from camp80.inputs import ANCHOR, ARRIVALS, NODE_COUNTS, anchor_classes, workloads


INPUTS = Path(__file__).resolve().parents[2] / "experiments" / "camp-v1.2" / "inputs"


class SharedTemplateTests(unittest.TestCase):
    def test_reference_does_not_change_when_node_proportion_changes(self):
        a, b = ("gpu", 0), ("gpu", 1)
        nodes = {a: Node(a, 4, Resources(12, 250), RAM_SYNERGY),
                 b: Node(b, 4, Resources(24, 500), RAM_SYNERGY)}
        config = GPUConfig("gpu", 1, 64, "dp")
        base = Resources(3, 62.5)
        grid = {Resources(c, r): c / 3 for c in (3, 6) for r in (62.5, 125)}
        p = make_profile("j", config, base, base, grid, "frozen", None, "1",
                         ram_unit=RAM_SYNERGY, profile_kind="shared_normalized_template")
        profiles = ResourceProfiles([p])
        opt_in = CampConfig(allow_simulation_profiles=True)
        first, second = [SiaDecision({"j": JobDecision(config, 1)}, {"j": (n,)}) for n in (a, b)]
        for node, decision in ((a, first), (b, second)):
            plan = camp_schedule(ClusterState(nodes), decision, profiles, opt_in, mode="A")
            self.assertEqual(plan.quotas["j", node], nodes[node].proportional(1))
        self.assertEqual(p.execution_ratio(base, nodes[b].proportional(1)), 1)
        self.assertEqual(p.execution_ratio(nodes[b].proportional(1), nodes[b].proportional(1)), 2)
        self.assertEqual(camp_schedule(ClusterState(nodes), second, profiles, mode="A")
                         .sensitivities["j"].category, Sensitivity.UNKNOWN)

    def test_oracle_accepts_realized_interpolation_without_overstating_result(self):
        base = Resources(3, 2)
        p = make_profile("j", GPUConfig("x", 1, 64, "dp"), base, base,
                         {base: 1, Resources(6, 2): 2}, "test", 1, "1")
        job = LocalJob("j", base, base, None, False, p, 1, Sensitivity.CPU)
        self.assertEqual(discrete_oracle([job], Resources(4.5, 2)), 1)
        self.assertAlmostEqual(discrete_oracle([job], Resources(4.5, 2),
                                               realized={"j": Resources(4.5, 2)}), 1.5)

    def test_real_sia_80_gpu_layout_and_anchored_categories(self):
        catalog = json.loads((INPUTS / "synergy_catalog.json").read_text())
        cases = workloads(catalog, 0)
        self.assertEqual(ANCHOR, Resources(6, 62.5))
        classes = anchor_classes(catalog)
        rich_classes = collections.Counter(classes[j.synergy_template[:-2]] for j in cases["W2"])
        self.assertEqual(rich_classes, {"cpu-sensitive": 24, "ram-sensitive": 24,
                                        "dual-sensitive": 16, "insensitive": 16})
        nodes = make_nodes(json.loads((INPUTS / "P4.json").read_text())
                           ["workloads"]["W2"]["node_capacities"])
        self.assertEqual(len(nodes), 20)
        self.assertEqual(sum(n.gpus for n in nodes.values()), 80)
        self.assertTrue(all(len({n.capacity for k, n in nodes.items() if k[0] == gpu}) > 1
                            for gpu in NODE_COUNTS))
        for cohort in cases.values():
            self.assertEqual(collections.Counter(j.arrival_s for j in cohort),
                             dict.fromkeys(ARRIVALS, 20))
        for name in {j.application for j in cases["W2"]}:
            batch = next(j.requested_batch_size for j in cases["W2"] if j.application == name)
            throughputs, translated = model(name, 1, batch)
            self.assertEqual(set(throughputs), set(NODE_COUNTS))
            self.assertTrue(all(key.gpu_count == 1 and key.batch_size > 0
                                for key, _, _ in translated.values()))


if __name__ == "__main__":
    unittest.main()
