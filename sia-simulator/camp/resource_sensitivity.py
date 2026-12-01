"""Per-axis joint-response sensitivity with configuration-scoped hysteresis."""

from dataclasses import dataclass
from enum import Enum

from .model import EPS, Resources
from .resource_profile import SIMULATION_KINDS


class Sensitivity(str, Enum):
    CPU = "cpu-sensitive"
    RAM = "ram-sensitive"
    DUAL = "dual-sensitive"
    INSENSITIVE = "insensitive"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ResourceSensitivity:
    category: Sensitivity
    delta: Resources
    demand: Resources
    marginal_gain: Resources
    reason: str


def classify_resource_sensitivity(profile, config, previous=None, *, baseline=None):
    zero = Resources(0, 0)
    if profile is None:
        return ResourceSensitivity(Sensitivity.UNKNOWN, zero, zero, zero, "missing exact configuration")
    simulation = profile.profile_kind in SIMULATION_KINDS
    if simulation and not config.allow_simulation_profiles:
        return ResourceSensitivity(Sensitivity.UNKNOWN, zero, zero, zero, "simulation profile disabled")
    if not simulation and profile.profile_confidence < config.min_confidence:
        reason = "insufficient confidence"
        return ResourceSensitivity(Sensitivity.UNKNOWN, zero, zero, zero, reason)
    base, optimum = baseline or profile.baseline, profile.optimal
    delta = optimum - base
    demand = Resources(delta.cpu / max(base.cpu, EPS), delta.ram / max(base.ram, EPS))

    def marginal(axis):
        old = getattr(base, axis)
        new = getattr(optimum, axis)
        if new <= old + config.demand_tolerance * max(old, EPS):
            return 0.0
        # Test the axis at the baseline and with the other bottleneck relieved.
        # The second comparison identifies joint-only gains.
        if axis == "cpu":
            raised = Resources(new, base.ram)
            controlled = Resources(old, optimum.ram)
        else:
            raised = Resources(base.cpu, new)
            controlled = Resources(optimum.cpu, old)
        return max(profile.ratio(raised, base), profile.ratio(optimum, controlled)) - 1

    gain = Resources(marginal("cpu"), marginal("ram"))
    was_cpu = previous in (Sensitivity.CPU, Sensitivity.DUAL)
    was_ram = previous in (Sensitivity.RAM, Sensitivity.DUAL)
    cpu = gain.cpu >= (config.sensitivity_exit if was_cpu else config.sensitivity_enter)
    ram = gain.ram >= (config.sensitivity_exit if was_ram else config.sensitivity_enter)
    categories = {
        (True, True): Sensitivity.DUAL, (True, False): Sensitivity.CPU,
        (False, True): Sensitivity.RAM, (False, False): Sensitivity.INSENSITIVE,
    }
    return ResourceSensitivity(categories[cpu, ram], delta, demand, gain,
                               "joint-response marginal gains")
