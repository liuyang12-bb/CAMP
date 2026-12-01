import unittest
from dataclasses import replace

from camp import camp_schedule
from camp.auditor import AllocationAuditor
from camp.model import (
    AllocationError, CampConfig, ClusterState, GPUConfig, JobDecision, Node,
    Resources, SiaDecision,
)
from camp.resource_profile import ResourceProfiles, from_synergy, make_profile
from camp.resource_sensitivity import Sensitivity, classify_resource_sensitivity


A, B, C = ("a", 0), ("a", 1), ("b", 0)


def decision(gpus=2, kind="a", nodes=1, **kwargs):
    return JobDecision(GPUConfig(kind, gpus, 64, "dp"), nodes, **kwargs)


def fixture():
    return {n: Node(n, 4, Resources(8, 8)) for n in (A, B, C)}


def profile(job, d, target, *, base=Resources(4, 4), confidence=1, minimum=Resources(1, 1)):
    surface = {Resources(x, y): min(1, x / target.cpu, y / target.ram)
               for x in range(1, 9) for y in range(1, 9)}
    return make_profile(job, d.config, base, minimum, surface, "test", confidence, "1")


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.d = decision()
        self.config = CampConfig()

    def test_all_sensitivity_categories(self):
        for target, expected in [
            (Resources(7, 2), Sensitivity.CPU), (Resources(2, 7), Sensitivity.RAM),
            (Resources(7, 7), Sensitivity.DUAL), (Resources(2, 2), Sensitivity.INSENSITIVE),
        ]:
            with self.subTest(target=target):
                p = profile("j", self.d, target)
                out = classify_resource_sensitivity(p, self.config)
                self.assertEqual(out.category, expected)

    def test_missing_and_low_confidence_are_unknown(self):
        low = profile("j", self.d, Resources(2, 2), confidence=0.5)
        for p in (None, low):
            self.assertEqual(classify_resource_sensitivity(p, self.config).category,
                             Sensitivity.UNKNOWN)
        source = ResourceProfiles([low])
        self.assertIsNone(source.get("j", replace(self.d.config, batch_size=128)))

    def test_joint_response_is_not_product(self):
        p = profile("j", self.d, Resources(8, 8))
        self.assertAlmostEqual(p.rate(Resources(4, 4)), 0.5)
        self.assertNotAlmostEqual(p.rate(Resources(4, 4)),
                                  p.rate(Resources(4, 8)) * p.rate(Resources(8, 4)))
        self.assertAlmostEqual(p.rate(Resources(4.5, 4.5)), 0.53125)

    def test_synergy_import_preserves_joint_epoch_time(self):
        data = [{}, {"1.0": {"0": 2, "100": 1}, "2": {"0": 2, "100": .5}}, {}]
        p = from_synergy("j", self.d.config, data, baseline=Resources(1, 1),
                         minimum=Resources(1, 1), dataset_gib=2, working_set_gib=1,
                         cache_validated=True, source="test", version="1", confidence=1)
        self.assertEqual(p.rate(Resources(2, 3)), 2)
        with self.assertRaisesRegex(ValueError, "cache behavior"):
            from_synergy("j", self.d.config, data, baseline=p.baseline,
                         minimum=p.minimum, dataset_gib=2, working_set_gib=1,
                         cache_validated=False, source="test", version="1", confidence=1)

    def test_hysteresis(self):
        p = profile("j", self.d, Resources(5, 4))
        config = replace(self.config, sensitivity_enter=.3, sensitivity_exit=.2)
        self.assertEqual(classify_resource_sensitivity(p, config).category, Sensitivity.INSENSITIVE)
        self.assertEqual(classify_resource_sensitivity(p, config, Sensitivity.CPU).category,
                         Sensitivity.CPU)


class PlacementTests(unittest.TestCase):
    def pair(self, left, right, *, state=None, placements=None, d=None, other=None, mode="D"):
        d = d or decision()
        other = other or d
        placements = placements or {"high": (A, A), "low": (B, B)}
        sia = SiaDecision({"high": d, "low": other}, placements)
        p = [profile("high", d, left), profile("low", other, right)]
        return camp_schedule(state or ClusterState(fixture()), sia, ResourceProfiles(p), mode=mode)

    def test_cpu_ram_and_two_axis_pairs(self):
        for targets in [(Resources(6, 4), Resources(2, 4)),
                        (Resources(4, 6), Resources(4, 2)),
                        (Resources(6, 2), Resources(2, 6))]:
            with self.subTest(targets=targets):
                result = self.pair(*targets)
                pair, = result.pairing.pairs
                self.assertGreater(pair.gain, 0)
                self.assertEqual(result.placement.placements["high"], (A, A))
                self.assertEqual(result.placement.placements["low"], (A, A))
                self.assertEqual(result.quotas["high", A], targets[0])

    def test_two_insensitive_jobs_are_not_forced_together(self):
        result = self.pair(Resources(2, 2), Resources(2, 2))
        self.assertFalse(result.pairing.pairs)
        self.assertEqual(result.placement.placements["low"], (B, B))

    def test_placement_only_keeps_proportional_quotas(self):
        result = self.pair(Resources(6, 2), Resources(2, 6), mode="C")
        self.assertTrue(result.pairing.pairs)
        self.assertEqual(result.quotas["high", A], Resources(4, 4))

    def test_heterogeneous_jobs_cannot_pair(self):
        result = self.pair(Resources(6, 2), Resources(2, 6), other=decision(kind="b"),
                           placements={"high": (A, A), "low": (C, C)})
        self.assertFalse(result.pairing.pairs)
        self.assertEqual(result.placement.placements["low"], (C, C))

    def test_pinned_running_job_can_anchor_new_job(self):
        result = self.pair(Resources(6, 2), Resources(2, 6),
                           state=ClusterState(fixture(), {"high": (B, B)}))
        self.assertEqual(result.placement.placements["high"], (B, B))
        self.assertEqual(result.placement.placements["low"], (B, B))

    def test_pinned_jobs_on_distinct_nodes_are_retained(self):
        state = ClusterState(fixture(), {"high": (B, B), "low": (A, A)})
        result = self.pair(Resources(6, 2), Resources(2, 6), state=state)
        self.assertFalse(result.pairing.pairs)
        self.assertEqual(result.placement.placements, state.previous)

    def test_whole_node_and_cross_node_dp(self):
        for chosen, native in [(decision(4), (B,) * 4), (decision(8, nodes=2), (B,) * 4 + (A,) * 4),
                               (decision(6, nodes=2, category="rigid"), (B,) * 4 + (A,) * 2)]:
            with self.subTest(chosen=chosen):
                result = camp_schedule(ClusterState(fixture()), SiaDecision({"x": chosen}, {"x": native}))
                self.assertEqual(result.placement.placements["x"], native)

    def test_pair_gpu_capacity_and_native_single_fallback(self):
        d, other = decision(3, category="rigid"), decision(2)
        sia = SiaDecision({"high": d, "low": other}, {"high": (A,) * 3, "low": (B,) * 2})
        table = ResourceProfiles([
            profile("high", d, Resources(8, 2), base=Resources(6, 6)),
            profile("low", other, Resources(2, 6)),
        ])
        out = camp_schedule(ClusterState(fixture()), sia, table)
        self.assertFalse(out.pairing.pairs)
        self.assertEqual(out.placement.placements, sia.native)

    def test_checkpoint_locks_job_and_quota(self):
        d = decision(checkpoint=True)
        old = {"j": (A, A)}
        state = ClusterState(fixture(), old, {("j", A): Resources(5, 4)},
                             checkpoint_jobs=frozenset({"j"}))
        out = camp_schedule(state, SiaDecision({"j": d}, {"j": (B, B)}))
        self.assertEqual(out.placement.placements, old)
        self.assertEqual(out.quotas["j", A], Resources(5, 4))
        with self.assertRaises(AllocationError):
            camp_schedule(state, SiaDecision({}, {}))

    def test_checkpoint_lock_survives_missing_profile_and_below_baseline_quota(self):
        d = decision(checkpoint=True)
        state = ClusterState(fixture(), {"j": (A, A)}, {("j", A): Resources(2, 3)})
        out = camp_schedule(state, SiaDecision({"j": d}, {"j": (A, A)}))
        self.assertEqual(out.quotas["j", A], Resources(2, 3))

    def test_incompatible_minima_never_commit_over_capacity(self):
        d = decision()
        sia = SiaDecision({"x": d, "y": d}, {"x": (A, A), "y": (A, A)})
        rows = [profile(j, d, Resources(7, 7), minimum=Resources(5, 5)) for j in sia.jobs]
        with self.assertRaisesRegex(AllocationError, "proportional quotas"):
            camp_schedule(ClusterState(fixture()), sia, ResourceProfiles(rows))

    def test_minimum_rejection_prevents_pairing_and_uses_proportional_for_unprofiled(self):
        d = decision()
        sia = SiaDecision({"x": d, "y": d}, {"x": (A, A), "y": (B, B)})
        rows = [profile("x", d, Resources(6, 6), minimum=Resources(5, 5))]
        result = camp_schedule(ClusterState(fixture()), sia, ResourceProfiles(rows))
        self.assertFalse(result.pairing.pairs)
        self.assertEqual(result.quotas["y", B], Resources(4, 4))
        self.assertGreaterEqual(result.quotas["x", A].cpu, 5)

    def test_impossible_stability_rejects_without_move(self):
        state = ClusterState(fixture(), {"x": (A, A), "y": (B, B)})
        sia = SiaDecision({"x": decision(), "y": decision(), "z": decision(4)},
                          {"x": (B, B), "y": (B, B), "z": (A,) * 4})
        with self.assertRaisesRegex(AllocationError, "conflicts with stable"):
            camp_schedule(state, sia)

    def test_cpu_and_ram_rollback_and_observed_usage(self):
        d = decision()
        sia = SiaDecision({"x": d, "new": d}, {"x": (A, A), "new": (A, A)})
        table = ResourceProfiles([profile("x", d, Resources(7, 7))])
        old_quota = {("x", A): Resources(7, 7)}
        state = ClusterState(fixture(), {"x": (A, A)}, old_quota, {("x", A): 4})
        out = camp_schedule(state, sia, table)
        self.assertEqual(out.quotas["x", A], Resources(4, 4))
        self.assertEqual(out.diagnostics["rollback"][0]["reclaimed"], Resources(3, 3))
        for usage in ({}, {("x", A): 5}):
            with self.assertRaises(AllocationError):
                camp_schedule(replace(state, ram_usage=usage), sia, table)

    def test_resource_optimum_above_capacity_is_bounded(self):
        result = self.pair(Resources(7, 2), Resources(2, 7))
        sum_cpu = sum(q.cpu for (_, n), q in result.quotas.items() if n == A)
        sum_ram = sum(q.ram for (_, n), q in result.quotas.items() if n == A)
        self.assertLessEqual(max(sum_cpu, sum_ram), 8)

    def test_pair_does_not_take_another_jobs_proportional_quota(self):
        node = Node(A, 8, Resources(16, 16))
        one = decision(1)
        two = decision()
        jobs = {"j0": one, "j1": two, "j2": two, "j3": two}
        sia = SiaDecision(jobs, {"j0": (A,), "j1": (A, A), "j2": (A, A), "j3": (A, A)})
        table = ResourceProfiles([
            profile("j0", one, Resources(1, 1), base=Resources(2, 2)),
            profile("j1", two, Resources(8, 6)),
            profile("j2", two, Resources(7, 7)),
            profile("j3", two, Resources(7, 7)),
        ])
        out = camp_schedule(ClusterState({A: node}), sia, table)
        self.assertTrue(out.pairing.pairs)
        for job, config in jobs.items():
            p = table.get(job, config.config)
            self.assertGreaterEqual(p.rate(out.quotas[job, A]), p.rate(p.baseline))

    def test_auditor_rejects_gpu_type_and_batch_changes(self):
        sia = SiaDecision({"x": decision()}, {"x": (A, A)})
        state = ClusterState(fixture())
        out = camp_schedule(state, sia)
        auditor = AllocationAuditor()
        with self.assertRaisesRegex(AllocationError, "batch"):
            auditor.audit(state, sia, out, {}, effective_batches={"x": 4})
        malformed = replace(out, placement=replace(out.placement, placements={"x": (C, C)}))
        with self.assertRaisesRegex(AllocationError, "GPU type"):
            auditor.audit(state, sia, malformed, {})


if __name__ == "__main__":
    unittest.main()
