"""Independent validation of the entire round before it can be applied."""

from collections import Counter
import math

from .model import AllocationError, EPS, RAM_GIB, RAM_SYNERGY, ZERO
from .placement import shape, unchanged
from .resource_profile import valid_resources


class AllocationAuditor:
    def validate_sia_decision(self, state, sia, preserve=True):
        if set(sia.native) != set(sia.jobs):
            raise AllocationError("Sia allocation and placement job sets differ")
        if preserve and not (state.checkpoint_jobs | state.service_jobs) <= sia.jobs.keys():
            raise AllocationError("Sia decision dropped a protected job")
        widths = {}
        for key, node in state.nodes.items():
            if (key != node.id or node.gpus <= 0 or not valid_resources(node.capacity)
                    or node.ram_unit not in {RAM_GIB, RAM_SYNERGY}):
                raise AllocationError(f"invalid node {key}")
            if widths.setdefault(key[0], node.gpus) != node.gpus:
                raise AllocationError(f"inconsistent GPU width for {key[0]}")
        for job, decision in sia.jobs.items():
            q = decision.config
            if (q.gpu_type not in widths or q.batch_size <= 0 or q.gpu_count <= 0
                or decision.scale_unit <= 0 or q.gpu_count % decision.scale_unit
                or not valid_resources(decision.service_floor)
                or not math.isfinite(decision.base_goodput) or decision.base_goodput < 0):
                raise AllocationError(f"invalid Sia configuration for {job}")
            width = widths[q.gpu_type]
            if (len(shape(decision, width)) != decision.logical_nodes
                or decision.category != "rigid" and q.gpu_count not in (1, 2, 4, 8)
                and q.gpu_count % width):
                raise AllocationError(f"invalid Sia logical topology for {job}")
            if preserve and job in state.checkpoint_jobs and not decision.checkpoint:
                raise AllocationError(f"missing checkpoint lock metadata for {job}")
            if preserve and decision.checkpoint:
                old = state.previous.get(job, ())
                if not old or any((job, node) not in state.quotas for node in old):
                    raise AllocationError(f"missing prior checkpoint allocation for {job}")
        self._gpu(state, sia, sia.native, False)

    def _gpu(self, state, sia, placements, strict):
        if set(placements) != set(sia.jobs):
            raise AllocationError("job set changed in placement")
        occupancy = Counter()
        for job, nodes in placements.items():
            decision = sia.jobs[job]
            if (len(nodes) != decision.config.gpu_count or any(
                n not in state.nodes or n[0] != decision.config.gpu_type for n in nodes
            )):
                raise AllocationError(f"GPU type, count or physical node changed for {job}")
            occupancy.update(nodes)
            if strict:
                physical = Counter(nodes)
                if sorted(physical.values()) != sorted(shape(decision, state.nodes[nodes[0]].gpus)):
                    raise AllocationError(f"illegal physical topology for {job}")
                old = state.previous.get(job, ())
                if old and (unchanged(decision, old) or decision.checkpoint
                            or decision.service_placement) and old != nodes:
                    raise AllocationError(f"protected physical placement changed for {job}")
        for node, used in occupancy.items():
            if used > state.nodes[node].gpus:
                raise AllocationError(f"GPU capacity exceeded on {node}")

    def audit(self, state, sia, result, profiles, strict=True, effective_batches=None):
        if result.configs != {j: d.config for j, d in sia.jobs.items()}:
            raise AllocationError("Sia GPU configuration or batch was altered")
        if effective_batches is not None and effective_batches != {
            j: d.config.batch_size for j, d in sia.jobs.items()
        }:
            raise AllocationError("effective batch differs from the original Sia transition")
        placements = result.placement.placements
        self._gpu(state, sia, placements, strict)
        used = dict.fromkeys(state.nodes, ZERO)
        expected = {(j, n) for j, locations in placements.items() for n in locations}
        if expected != result.quotas.keys():
            raise AllocationError("missing or extraneous node quota")
        for job, locations in placements.items():
            decision = sia.jobs[job]
            profile = profiles.get(job)
            for node, gpus in Counter(locations).items():
                key = job, node
                q = result.quotas[key]
                old = state.quotas.get(key)
                usage = state.ram_usage.get(key, old.ram if old is not None else 0)
                if not math.isfinite(usage) or usage < 0:
                    raise AllocationError(f"invalid RAM usage for {job}")
                proportional = state.nodes[node].proportional(gpus)
                supported = profile is not None and profile.supports(state.nodes[node], gpus)
                floor = profile.minimum if supported else (
                    old if decision.checkpoint and old is not None else proportional)
                if (not valid_resources(q) or not floor.fits(q)
                    or not decision.service_floor.fits(q) or usage > q.ram + EPS):
                    raise AllocationError(f"illegal CPU/RAM quota for {job} on {node}")
                if decision.checkpoint and old is not None and q != old:
                    raise AllocationError(f"checkpoint quota changed for {job}")
                used[node] += q
        for node, quota in used.items():
            if not quota.fits(state.nodes[node].capacity):
                raise AllocationError(f"CPU/RAM capacity exceeded on {node}")
