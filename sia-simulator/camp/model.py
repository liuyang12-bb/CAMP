"""Round inputs. Node capacities and submitted quotas use node totals."""

from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Mapping

EPS = 1e-8
NodeId = tuple[str, int]
Placement = tuple[NodeId, ...]
QuotaKey = tuple[str, NodeId]


class AllocationError(ValueError):
    pass


@dataclass(frozen=True)
class Resources:
    cpu: float
    ram: float

    def __add__(self, other):
        return Resources(self.cpu + other.cpu, self.ram + other.ram)

    def __sub__(self, other):
        return Resources(self.cpu - other.cpu, self.ram - other.ram)

    def __mul__(self, factor):
        return Resources(self.cpu * factor, self.ram * factor)

    def fits(self, capacity):
        return self.cpu <= capacity.cpu + EPS and self.ram <= capacity.ram + EPS

    def maximum(self, other):
        return Resources(max(self.cpu, other.cpu), max(self.ram, other.ram))


ZERO = Resources(0, 0)
RAM_GIB = "gib"
RAM_SYNERGY = "synergy_nominal"


def resources_for_gpus(per_gpu, gpus):
    if gpus < 1:
        raise ValueError("an actual GPU count is required")
    return per_gpu * gpus


@dataclass(frozen=True)
class GPUConfig:
    gpu_type: str
    gpu_count: int
    batch_size: int
    parallelism_type: str


@dataclass(frozen=True)
class Node:
    id: NodeId
    gpus: int
    capacity: Resources
    ram_unit: str = RAM_GIB

    def per_gpu(self):
        return self.capacity * (1 / self.gpus)

    def proportional(self, gpus):
        return resources_for_gpus(self.per_gpu(), gpus)


@dataclass(frozen=True)
class JobDecision:
    config: GPUConfig
    logical_nodes: int
    scale_unit: int = 1
    category: str = "adaptive"
    base_goodput: float = 1.0
    checkpoint: bool = False
    service_floor: Resources = ZERO
    service_placement: bool = False


@dataclass(frozen=True)
class SiaDecision:
    jobs: Mapping[str, JobDecision]
    native: Mapping[str, Placement]
    smart: bool = False


@dataclass(frozen=True)
class ClusterState:
    nodes: Mapping[NodeId, Node]
    previous: Mapping[str, Placement] = field(default_factory=dict)
    quotas: Mapping[QuotaKey, Resources] = field(default_factory=dict)
    ram_usage: Mapping[QuotaKey, float] = field(default_factory=dict)
    prior_sensitivity: Mapping = field(default_factory=dict)
    checkpoint_jobs: frozenset[str] = frozenset()
    service_jobs: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CampConfig:
    min_confidence: float = 0.8
    sensitivity_enter: float = 0.05
    sensitivity_exit: float = 0.03
    optimal_tolerance: float = 0.01
    demand_tolerance: float = 0.01
    min_pair_gain: float = 0.02
    candidate_limit: int = 8
    candidate_node_limit: int = 4
    local_option_limit: int = 12
    allow_simulation_profiles: bool = False
    pairing_version: str = "v1.1"
    local_allocator: str = "v1"
    local_iteration_limit: int = 64
    # RAM shrinking requires observations from the current node.
    ram_headroom: float = 0.0

    def __post_init__(self):
        if not (0 <= self.min_confidence <= 1
                and 0 < self.sensitivity_exit <= self.sensitivity_enter < 1
                and 0 <= self.optimal_tolerance < 1
                and 0 <= self.demand_tolerance < 1
                and math.isfinite(self.min_pair_gain) and self.min_pair_gain >= 0
                and math.isfinite(self.ram_headroom) and self.ram_headroom >= 0):
            raise ValueError("invalid CAMP policy thresholds")
        if (self.candidate_limit < 1 or self.candidate_node_limit < 1
                or self.local_option_limit < 5 or self.local_iteration_limit < 1):
            raise ValueError("CAMP candidate and quota option limits are too small")
        if self.pairing_version not in {"v1", "v1.1"} or self.local_allocator not in {"v1", "v2"}:
            raise ValueError("unknown CAMP pairing or allocator version")


@dataclass(frozen=True)
class PlacementResult:
    placements: Mapping[str, Placement]
    reasons: Mapping[str, str]


@dataclass(frozen=True)
class ScheduleResult:
    configs: Mapping[str, GPUConfig]
    placement: PlacementResult
    quotas: Mapping[QuotaKey, Resources]
    sensitivities: Mapping
    pairing: object
    diagnostics: Mapping


def frozen(mapping):
    return MappingProxyType(dict(mapping))


def counts(placement):
    result = {}
    for node in placement:
        result[node] = result.get(node, 0) + 1
    return result
