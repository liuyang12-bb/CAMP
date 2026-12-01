"""Joint response profiles and an adapter for Synergy's offline profiler output."""

from bisect import bisect_right
from dataclasses import dataclass
import math
import json
from pathlib import Path

from .model import EPS, GPUConfig, RAM_GIB, RAM_SYNERGY, Resources, frozen, resources_for_gpus

SIMULATION_KINDS = {"official_template", "synthetic_debug", "shared_normalized_template"}


def valid_resources(resources):
    return all(math.isfinite(x) and x >= 0 for x in (resources.cpu, resources.ram))


@dataclass(frozen=True)
class ResourceProfile:
    job_id: str
    config: GPUConfig
    baseline: Resources
    minimum: Resources
    optimal: Resources
    response_matrix: dict[Resources, float]
    profile_source: str
    profile_confidence: float | None
    profile_version: str
    projection_error: float | None = None
    ram_unit: str = RAM_GIB
    profile_kind: str = "measured"
    input_scope: str = "job_total"

    def __post_init__(self):
        matrix = self.response_matrix
        if not matrix or any(not valid_resources(k) or not math.isfinite(v) or v <= 0
                             for k, v in matrix.items()):
            raise ValueError("response matrix must contain positive finite rates")
        cpu = tuple(sorted({point.cpu for point in matrix}))
        ram = tuple(sorted({point.ram for point in matrix}))
        if len(matrix) != len(cpu) * len(ram):
            raise ValueError("response matrix must be a rectangular CPU/RAM grid")
        if not all(valid_resources(q) for q in (self.baseline, self.minimum, self.optimal)):
            raise ValueError("invalid quota in profile")
        if not self.minimum.fits(self.optimal):
            raise ValueError("profile minimum exceeds optimal quota")
        simulation = self.profile_kind in SIMULATION_KINDS
        confidence = self.profile_confidence
        if (not self.profile_source or not self.profile_version
                or confidence is None and not simulation
                or confidence is not None and not 0 <= confidence <= 1):
            raise ValueError("profile provenance and confidence are required")
        if self.ram_unit not in {RAM_GIB, RAM_SYNERGY} or self.input_scope not in {"job_total", "per_gpu"}:
            raise ValueError("unknown resource quantity scope or RAM unit")
        if self.projection_error is not None and (
            not math.isfinite(self.projection_error) or self.projection_error < 0
        ):
            raise ValueError("invalid projection error")
        object.__setattr__(self, "response_matrix", frozen(matrix))
        object.__setattr__(self, "_cpu", cpu)
        object.__setattr__(self, "_ram", ram)
        for q in (self.baseline, self.minimum, self.optimal):
            self.rate(q)

    def rate(self, quota):
        """Interpolate within the measured grid. Extra resources saturate at its edge."""
        point = self.response_matrix.get(quota)
        if point is not None:
            return point
        c0, c1, wc = _interval(self._cpu, quota.cpu)
        r0, r1, wr = _interval(self._ram, quota.ram)
        m = self.response_matrix
        lower = (1 - wc) * m[Resources(c0, r0)] + wc * m[Resources(c1, r0)]
        upper = (1 - wc) * m[Resources(c0, r1)] + wc * m[Resources(c1, r1)]
        return (1 - wr) * lower + wr * upper

    def ratio(self, quota, baseline=None):
        return self.rate(quota) / self.rate(baseline or self.baseline)

    def execution_ratio(self, quota, proportional):
        # Shared tables have a single source reference, even after a move to a
        # node with a different proportional CPU/RAM quota.
        reference = self.baseline if self.uses_node_reference else proportional
        return self.ratio(quota, reference)

    @property
    def uses_node_reference(self):
        return self.profile_kind == "shared_normalized_template"

    def supports(self, node, gpus):
        """A whole-job curve can be applied only on a node holding all its GPUs."""
        if (self.config.gpu_count != gpus or self.config.gpu_type != node.id[0]
                or self.ram_unit != node.ram_unit):
            return False
        proportional = node.proportional(gpus)
        if self.uses_node_reference:
            return self.minimum.fits(proportional)
        return proportional.fits(self.baseline) and self.baseline.fits(proportional)

    @property
    def cpu_axis(self):
        return self._cpu

    @property
    def ram_axis(self):
        return self._ram


def _interval(axis, value):
    if not math.isfinite(value) or value < axis[0] - EPS:
        raise ValueError("quota is below the profile grid")
    if value >= axis[-1] or len(axis) == 1:
        return axis[-1], axis[-1], 0
    i = max(0, bisect_right(axis, value) - 1)
    lo, hi = axis[i:i + 2]
    return lo, hi, max(0, (value - lo) / (hi - lo))


class ResourceProfiles:
    def __init__(self, profiles=()):
        self._profiles = {}
        for profile in profiles:
            key = profile.job_id, profile.config
            if key in self._profiles:
                raise ValueError(f"duplicate resource profile: {key}")
            self._profiles[key] = profile

    def get(self, job_id, config):
        return self._profiles.get((job_id, config))

    @classmethod
    def from_manifest(cls, path, tolerance=0.01):
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        profiles = []
        for record in payload["profiles"]:
            key = GPUConfig(**record["config"])
            provenance = record["provenance"]
            projected = provenance["kind"] == "validated-projection"
            if provenance["kind"] not in {"measured", "synergy", "validated-projection"}:
                raise ValueError("unrecognized resource profile provenance")
            error = provenance.get("relative_error")
            if projected and (error is None or not provenance.get("validation")):
                raise ValueError("a projection needs target validation and documented error")
            source = f'{provenance["kind"]}: {provenance["source"]}'
            if projected:
                source += f' (validation: {provenance["validation"]})'
            args = (record["job_id"], key)
            baseline = Resources(*record["baseline"])
            minimum = Resources(*record["minimum"])
            scope = record.get("quantity_scope", "job_total")
            unit = record.get("ram_unit", RAM_GIB)
            if provenance["kind"] == "synergy":
                if scope != "job_total" or unit != RAM_GIB:
                    raise ValueError("offline profiler requires job-total cores and GiB")
                artifact = json.loads((path.parent / record["artifact"]).read_text(encoding="utf-8"))
                profiles.append(from_synergy(
                    *args, artifact, baseline=baseline, minimum=minimum,
                    dataset_gib=record["dataset_gib"], working_set_gib=record["working_set_gib"],
                    cache_validated=record["cache_validated"], source=source,
                    version=provenance["version"], confidence=provenance["confidence"],
                    tolerance=tolerance,
                ))
            else:
                matrix = {Resources(cpu, ram): rate for cpu, ram, rate in record["matrix"]}
                profiles.append(make_profile(*args, baseline, minimum, matrix, source,
                                             provenance["confidence"], provenance["version"],
                                             tolerance, error, quantity_scope=scope, ram_unit=unit,
                                             profile_kind=provenance["kind"]))
        return cls(profiles)


def from_synergy(job_id, config, artifact, *, baseline, minimum, dataset_gib,
                 working_set_gib, cache_validated, source, version,
                 confidence, tolerance=0.01, projection_error=None):
    """Read upstream [iteration_times, epoch_time_matrix, storage_matrix].

    Config and memory metadata come from the profiling run manifest, together
    with validation of the training data loader's cache hit behavior.
    """
    if not cache_validated or dataset_gib <= 0 or working_set_gib < 0:
        raise ValueError("Synergy cache behavior and RAM footprint must be validated")
    _, times, _ = artifact
    matrix = {}
    for cpu, row in times.items():
        for pct, epoch_time in row.items():
            pct, epoch_time = float(pct), float(epoch_time)
            if not 0 <= pct <= 100 or not math.isfinite(epoch_time) or epoch_time <= 0:
                raise ValueError("invalid point in Synergy epoch time matrix")
            quota = Resources(float(cpu), working_set_gib + pct * dataset_gib / 100)
            matrix[quota] = 1 / epoch_time
    return make_profile(job_id, config, baseline, minimum, matrix, source, confidence,
                        version, tolerance, projection_error, profile_kind="synergy_profiler")


def make_profile(job_id, config, baseline, minimum, matrix, source, confidence,
                 version, tolerance=0.01, projection_error=None, *, quantity_scope="job_total",
                 ram_unit=RAM_GIB, profile_kind="measured"):
    """Convert input coordinates once to whole-job CPU cores and the declared RAM unit."""
    if quantity_scope == "per_gpu":
        gpus = config.gpu_count
        baseline = resources_for_gpus(baseline, gpus)
        minimum = resources_for_gpus(minimum, gpus)
        matrix = {resources_for_gpus(q, gpus): rate for q, rate in matrix.items()}
    feasible = {q: rate for q, rate in matrix.items() if minimum.fits(q)}
    if not feasible or not 0 <= tolerance < 1:
        raise ValueError("profile needs an eligible optimum and a valid tolerance")
    target = max(feasible.values()) * (1 - tolerance)
    optimal = min(
        (q for q, rate in feasible.items() if rate >= target),
        key=lambda q: (q.cpu / max(baseline.cpu, EPS) + q.ram / max(baseline.ram, EPS),
                       -matrix[q], q.cpu, q.ram),
    )
    return ResourceProfile(job_id, config, baseline, minimum, optimal, matrix,
                           source, confidence, version, projection_error, ram_unit,
                           profile_kind, quantity_scope)
