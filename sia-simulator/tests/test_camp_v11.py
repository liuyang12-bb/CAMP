import unittest
from dataclasses import replace

from camp import camp_schedule
from camp.auditor import AllocationAuditor
from camp.matcher import ResourceComplementaryMatcher
from camp.model import (
    RAM_SYNERGY, AllocationError, CampConfig, ClusterState, Node, Resources,
    SiaDecision, resources_for_gpus,
)
from camp.node_allocator import NodeLocalResourceAllocator, local_job
from camp.placement import ResourceAwarePlacer
from camp.resource_profile import ResourceProfiles, make_profile
from camp.resource_sensitivity import Sensitivity, classify_resource_sensitivity
from test_camp import A, B, decision, fixture, profile


class UnitAuditTests(unittest.TestCase):
    def test_per_gpu_axes_convert_once(self):
        base = Resources(3, 16)
        for gpus in (1, 2, 4, 8):
            with self.subTest(gpus=gpus):
                d = decision(gpus)
                template = {Resources(c, 16): rate for c, rate in ((3, 1), (4, 2))}
                p = make_profile("job", d.config, base, base, template, "test", 1, "1",
                                 quantity_scope="per_gpu")
                self.assertEqual(p.baseline, Resources(3 * gpus, 16 * gpus))
                self.assertEqual(p.minimum, p.baseline)
                self.assertEqual(p.optimal, Resources(4 * gpus, 16 * gpus))
                self.assertEqual(p.rate(p.optimal), 2)
                node = Node(A, 8, resources_for_gpus(base, 8))
                self.assertTrue(p.supports(node, gpus))
                state = ClusterState({A: node})
                sia = SiaDecision({"job": d}, {"job": (A,) * gpus})
                out = camp_schedule(state, sia, ResourceProfiles([p]), mode="A")
                self.assertEqual(out.quotas["job", A], p.baseline)

    def test_profiler_job_totals_are_not_multiplied(self):
        p = profile("job", decision(2), Resources(6, 4))
        self.assertEqual(p.baseline, Resources(4, 4))
        self.assertEqual(p.optimal, Resources(6, 4))

    def test_multinode_totals_and_per_node_audit(self):
        state = ClusterState({n: Node(n, 4, Resources(12, 64)) for n in (A, B)})
        for gpus in (6, 8):
            with self.subTest(gpus=gpus):
                d = decision(gpus, nodes=2, category="rigid" if gpus == 6 else "adaptive")
                sia = SiaDecision({"job": d}, {"job": (A,) * 4 + (B,) * (gpus - 4)})
                out = camp_schedule(state, sia)
                self.assertEqual(out.quotas["job", A], Resources(12, 64))
                self.assertEqual(out.quotas["job", B], Resources(3 * (gpus - 4), 16 * (gpus - 4)))
                # Preserve the cluster totals while moving capacity from B to A.
                excess = dict(out.quotas)
                excess["job", A] += Resources(1, 1)
                excess["job", B] -= Resources(1, 1)
                with self.assertRaisesRegex(AllocationError, "illegal CPU/RAM quota|capacity exceeded"):
                    AllocationAuditor().audit(state, sia, replace(out, quotas=excess), {})

    def test_multinode_rejects_overcapacity_even_with_idle_node(self):
        state = ClusterState(fixture())
        sia = SiaDecision({"job": decision(8, nodes=2)}, {"job": (A,) * 4 + (B,) * 4})
        out = camp_schedule(state, sia)
        changed = {**out.quotas, ("job", A): Resources(9, 8)}
        with self.assertRaisesRegex(AllocationError, "capacity exceeded on"):
            AllocationAuditor().audit(state, sia, replace(out, quotas=changed), {})

    def test_public_template_requires_opt_in_and_matching_unit(self):
        base = Resources(2, 2)
        d = decision(1)
        p = make_profile("job", d.config, base, base, {base: 1}, "test", None, "1",
                         quantity_scope="per_gpu", ram_unit=RAM_SYNERGY,
                         profile_kind="official_template")
        sia = SiaDecision({"job": d}, {"job": (A,)})
        profile_set = ResourceProfiles([p])
        with_nominal_units = ClusterState({A: replace(fixture()[A], ram_unit=RAM_SYNERGY)})
        self.assertEqual(camp_schedule(with_nominal_units, sia, profile_set)
                         .sensitivities["job"].category, Sensitivity.UNKNOWN)
        sim = CampConfig(allow_simulation_profiles=True)
        self.assertEqual(camp_schedule(ClusterState(fixture()), sia, profile_set, sim)
                         .sensitivities["job"].category, Sensitivity.UNKNOWN)
        self.assertEqual(camp_schedule(with_nominal_units, sia, profile_set, sim)
                         .sensitivities["job"].category, Sensitivity.INSENSITIVE)


class PairingAuditTests(unittest.TestCase):
    def setUp(self):
        self.jobs = {"high": decision(1), "low": decision(1), "resident": decision(2)}
        self.sia = SiaDecision(self.jobs, {"high": (A,), "low": (B,), "resident": (A, A)})
        base = {"base": Resources(2, 2)}
        self.profiles = ResourceProfiles([
            profile("high", self.jobs["high"], Resources(6, 2), **base),
            profile("low", self.jobs["low"], Resources(1, 2), **base),
        ])

    def test_first_node_low_gain_then_second_node_success(self):
        state = ClusterState(fixture())
        result = camp_schedule(state, self.sia, self.profiles, CampConfig(min_pair_gain=.25))
        pair, = result.pairing.pairs
        self.assertEqual(pair.node, B)
        diagnostics = result.pairing.diagnostics
        self.assertEqual(diagnostics.node_checks, 2)
        first, second = diagnostics.node_trials
        self.assertEqual(first["candidate_node"], A)
        self.assertEqual(first["rejection_reason"], "joint Goodput below threshold")
        self.assertTrue(second["selected"])
        self.assertGreaterEqual(second["affected_goodput_after"], second["affected_goodput_before"])

    def test_all_candidates_fail_and_bounded_scan_stops(self):
        state = ClusterState(fixture())
        for config, expected in ((CampConfig(min_pair_gain=1.1), 2),
                                 (CampConfig(min_pair_gain=.25, candidate_node_limit=1), 1)):
            result = camp_schedule(state, self.sia, self.profiles, config)
            self.assertEqual(result.pairing.diagnostics.node_checks, expected)
            self.assertFalse(result.pairing.pairs)
            self.assertEqual(result.placement.placements, self.sia.native)

    def test_positive_pair_rejected_when_resident_loss_is_larger(self):
        state = ClusterState(fixture())
        jobs = {j: decision(1, base_goodput=10 if j == "0-resident" else 1)
                for j in ("0-resident", "a-high", "b-low")}
        sia = SiaDecision(jobs, dict.fromkeys(jobs, (A,)))
        targets = {"0-resident": Resources(5, 2), "a-high": Resources(3, 2),
                   "b-low": Resources(1, 2)}
        profiles = {j: profile(j, d, targets[j], base=Resources(2, 2)) for j, d in jobs.items()}
        config = CampConfig()
        sensitivities = {j: classify_resource_sensitivity(p, config) for j, p in profiles.items()}
        placer = ResourceAwarePlacer(state, sia)
        matcher = ResourceComplementaryMatcher(state, sia, profiles, sensitivities, placer,
                                                NodeLocalResourceAllocator(config), config)
        match, audit = matcher._evaluate_node("a-high", "b-low", A, {"0-resident"}, 1)
        self.assertIsNone(match)
        self.assertGreater(audit["pair_gain"], 0)
        self.assertLess(audit["other_jobs_goodput_change"]["0-resident"], 0)
        self.assertLess(audit["node_goodput_after"], audit["node_goodput_before"])

    def test_marginal_allocator_is_independent_of_input_order(self):
        state = ClusterState(fixture())
        jobs = {"low-gain": decision(1), "high-gain": decision(1, base_goodput=2),
                "resident": decision(2, checkpoint=True)}
        sia = SiaDecision(jobs, {"low-gain": (A,), "high-gain": (A,), "resident": (A, A)})
        state = replace(state, previous={"resident": (A, A)}, quotas={("resident", A): Resources(2, 4)})
        table = {j: profile(j, jobs[j], Resources(6, 2), base=Resources(2, 2))
                 for j in ("low-gain", "high-gain")}
        config = CampConfig(local_allocator="v2")
        sensitivities = {j: classify_resource_sensitivity(table.get(j), config) for j in jobs}
        entries = [local_job(state, sia, table, sensitivities, j, state.nodes[A], len(sia.native[j]))
                   for j in jobs]
        allocator = NodeLocalResourceAllocator(config)
        first, _, _ = allocator.allocate(entries, state.nodes[A].capacity)
        second, _, _ = allocator.allocate(list(reversed(entries)), state.nodes[A].capacity)
        self.assertEqual(first, second)
        self.assertEqual(first["resident"], Resources(2, 4))
        self.assertGreater(first["high-gain"].cpu, first["low-gain"].cpu)

    def test_marginal_allocator_keeps_rollback_and_ram_protection(self):
        state = ClusterState(fixture(), previous={"run": (A, A)},
                             quotas={("run", A): Resources(7, 7)}, ram_usage={("run", A): 4})
        d = decision()
        sia = SiaDecision({"run": d, "new": d}, {"run": (A, A), "new": (A, A)})
        profile_set = ResourceProfiles([profile("run", d, Resources(7, 7))])
        v2 = CampConfig(local_allocator="v2")
        result = camp_schedule(state, sia, profile_set, v2)
        self.assertEqual(result.diagnostics["rollback"][0]["reclaimed"], Resources(3, 3))
        self.assertEqual(result.quotas["run", A], Resources(4, 4))
        with self.assertRaises(AllocationError):
            camp_schedule(replace(state, ram_usage={("run", A): 5}), sia, profile_set, v2)
