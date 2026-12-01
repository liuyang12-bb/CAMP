from contextlib import redirect_stdout
from dataclasses import replace
import io
import unittest
from unittest.mock import patch

import pandas as pd

import simulator_config
from camp.model import AllocationError, GPUConfig, Resources
from camp.oracle import discrete_oracle
from camp.node_allocator import LocalJob
from camp.resource_sensitivity import Sensitivity
from camp.resource_profile import ResourceProfiles, make_profile
from camp.simulator import CampCluster, CampPolicy, effective_batch
from cluster import Cluster
from sia import SiaPolicy


class NativeRecorder(SiaPolicy):
    def finalize_placements(self, job_allocs, job_placements, jobs):
        self.raw = job_allocs
        return job_placements


def make_cluster(mode=None, adaptive=False, replicas=2, batch=128):
    nodes, widths = {"rtx": 2}, {"rtx": 8}
    workload = pd.DataFrame([{
        "name": "cifar10-0", "application": "cifar10", "time": 0, "num_replicas": replicas,
        "batch_size": batch, "category": "adaptive" if adaptive else "rigid",
    }])
    policy = (CampPolicy if mode else NativeRecorder)(p_fairness=-0.5)
    policy.populate_valid_configs(nodes, widths, nodes)
    if mode:
        cluster = CampCluster(workload, policy, nodes, widths, nodes, mode=mode,
                              capacities={"rtx": Resources(24, 32)}, profiles=ResourceProfiles())
    else:
        cluster = Cluster(workload, policy, nodes, widths, nodes)
    if adaptive:
        cluster.jobs[0].seed_profiles(1, 2)
    else:
        cluster.jobs[0].seed_profiles_rigid(widths)
    return cluster


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        output = redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        patcher = patch.multiple(simulator_config, sia_solver_verbose=False, sia_solver_num_threads=1)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_original_sia_allocation_placement_batch_and_jct(self):
        native, camp = make_cluster(), make_cluster("D")
        for _ in range(20):
            native.step(600)
            camp.step(600)
            self.assertEqual(native.allocations, camp.allocations)
            self.assertEqual(native.jobs[0].progress, camp.jobs[0].progress)
            self.assertEqual(native.jobs[0].num_restarts, camp.jobs[0].num_restarts)
            self.assertEqual(effective_batch(native.jobs[0]), effective_batch(camp.jobs[0]))
            if camp.camp_rounds[-1][0] == camp.current_time:
                raw = camp.camp_rounds[-1][1]
                self.assertEqual(native.policy.raw, raw)
            if native.all_complete():
                break
        self.assertTrue(native.all_complete())
        self.assertEqual(native.get_jcts(), camp.get_jcts())

    def test_adaptive_allocation_and_native_batch_decision(self):
        native, camp = make_cluster(adaptive=True), make_cluster("D", adaptive=True)
        for _ in range(3):
            native.step(60)
            camp.step(60)
            self.assertEqual(native.policy.raw, camp.camp_rounds[-1][1])
            self.assertEqual(native.allocations, camp.allocations)
            self.assertEqual(effective_batch(native.jobs[0]), effective_batch(camp.jobs[0]))
            self.assertEqual(native.jobs[0].progress, camp.jobs[0].progress)

    def test_cbc_cross_node_dp_and_checkpoint(self):
        native = make_cluster(replicas=16, batch=512)
        camp = make_cluster("D", replicas=16, batch=512)
        for _ in range(2):
            native.step(15)
            camp.step(15)
            _, raw, _, decision = camp.camp_rounds[-1]
            self.assertEqual(native.policy.raw, raw)
            self.assertEqual(native.allocations, camp.allocations)
            self.assertEqual(camp.jobs[0].placement, (8, 8))
            self.assertEqual(effective_batch(native.jobs[0]), effective_batch(camp.jobs[0]))
            self.assertEqual(set(decision.quotas.values()), {Resources(24, 32)})

    def test_failed_post_transition_audit_leaves_live_state_intact(self):
        cluster = make_cluster("D")
        jobs = cluster.jobs
        allocations = cluster.allocations
        policy = cluster.policy
        from camp import camp_schedule

        def corrupt(*args, **kwargs):
            proposal = camp_schedule(*args, **kwargs)
            bad_configs = {name: replace(config, batch_size=1)
                           for name, config in proposal.configs.items()}
            return replace(proposal, configs=bad_configs)

        with patch("camp.simulator.camp_schedule", side_effect=corrupt):
            with self.assertRaisesRegex(AllocationError, "configuration or batch"):
                cluster.optimize_policy()
        self.assertIs(cluster.jobs, jobs)
        self.assertIs(cluster.allocations, allocations)
        self.assertIs(cluster.policy, policy)
        self.assertEqual(cluster.jobs[0].placement, ())
        self.assertEqual(cluster.policy.objective_values, [])
        self.assertEqual(cluster.camp_quotas, {})

    def test_oracle_respects_fixed_floors(self):
        job = LocalJob("job", Resources(2, 2), Resources(2, 2),
                       None, False, None, 3, Sensitivity.UNKNOWN)
        self.assertEqual(discrete_oracle([job, job], Resources(4, 4)), 6)
        with self.assertRaises(ValueError):
            discrete_oracle([job, job], Resources(3, 4))

    def test_proportional_oracle_cannot_trade_away_one_jobs_throughput(self):
        base, floor = Resources(2, 2), Resources(1, 1)
        config = GPUConfig("test", 1, 64, "dp")
        first = {Resources(c, r): {1: .25, 2: 1, 3: 4}[min(c, r)]
                 for c in range(1, 4) for r in range(1, 4)}
        second = {q: min(1, min(q.cpu, q.ram) / 2) for q in first}
        jobs = []
        for name, matrix in [("sensitive", first), ("resident", second)]:
            profile = make_profile(name, config, base, floor, matrix, "test", 1, "1")
            jobs.append(LocalJob(name, base, floor, None, False, profile, 1, Sensitivity.DUAL))
        self.assertEqual(discrete_oracle(jobs, Resources(4, 4)), 4.5)
        self.assertEqual(discrete_oracle(jobs, Resources(4, 4), preserve_proportional=True), 2)
