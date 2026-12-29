"""Small qualified spaces; seeds, deadlines, references are never tunable."""
from __future__ import annotations

import math
import numbers

SOLVER_ORDER = ["CLK", "EAX", "LKH", "MAOS", "CONCORDE"]
PATCH_PROFILES = {"none": (0, 1), "light": (2, 1), "strong": (3, 2)}
BASE_CONFIGURATIONS = {
    "CLK": {"K": 3, "I": 4, "q": 2},
    "LKH": {"MOVE_TYPE": 5, "MAX_CANDIDATES": 5, "PATCH_PROFILE": "none", "GAIN23": "YES"},
    "EAX": {"population": 200, "children": 100, "depth": 20},
    "MAOS": {"N": 100, "Cd": 1.0, "Nmtm": 20, "Knni": 20},
    "CONCORDE": {"C": 16, "dfs": False, "m": False, "U": False},
}
DOMAINS = {
    "CLK": {"K": [0, 1, 2, 3], "I": [1, 2, 4], "q": [1, 2, 3, 5]},
    "LKH": {"MOVE_TYPE": [3, 5], "MAX_CANDIDATES": [3, 5, 10],
            "PATCH_PROFILE": list(PATCH_PROFILES), "GAIN23": ["YES", "NO"]},
    "EAX": {"population": [20, 50, 100, 200], "children": [5, 10, 20, 50, 100], "depth": [5, 10, 20, 40]},
    "MAOS": {"N": [20, 50, 100, 200], "Cd": [0.5, 2.0], "Nmtm": [5, 10, 20, 40], "Knni": [10, 20, 40]},
    "CONCORDE": {"C": [8, 12, 16], "dfs": [False, True], "m": [False, True], "U": [False, True]},
}


def base_configuration(solver):
    try:
        return dict(BASE_CONFIGURATIONS[solver])
    except KeyError as exc:
        raise ValueError(f"Unknown solver: {solver}") from exc


def validate_configuration(solver, config, n_nodes=None):
    """Return a full effective configuration, rejecting inactive/unknown aliases.

    Per-instance depth clipping is part of the frozen adapter normalization,
    applied identically to all policies; callers retain the requested dictionary.
    Derived LKH patching values are explicit native parameters, not extra knobs.
    """
    base = base_configuration(solver)
    if not isinstance(config, dict):
        config = dict(config)
    unknown = set(config) - set(base)
    if unknown:
        raise ValueError(f"Unknown/inactive {solver} parameters: {sorted(unknown)}")
    result = dict(base, **config)
    for key, value in result.items():
        domain = DOMAINS[solver][key]
        if solver == "MAOS" and key == "Cd":
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or not 0.5 <= value <= 2.0:
                raise ValueError("MAOS Cd must be finite in [0.5,2]")
            result[key] = float(value)
        elif isinstance(domain[0], bool):
            if not isinstance(value, bool):
                raise ValueError(f"{solver} {key} requires a boolean")
        elif isinstance(domain[0], int):
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value not in domain:
                raise ValueError(f"{solver} {key} must be one of {domain}")
            result[key] = int(value)
        elif value not in domain:
            raise ValueError(f"{solver} {key} must be one of {domain}")
    if n_nodes is not None:
        if isinstance(n_nodes, bool) or not isinstance(n_nodes, numbers.Integral) or n_nodes < 2:
            raise ValueError("n_nodes must be an integer >=2")
        if solver == "EAX":
            result["depth"] = min(result["depth"], n_nodes - 1)
        elif solver == "MAOS":
            result["Knni"] = min(result["Knni"], n_nodes - 1)
        elif solver == "LKH":
            result["MAX_CANDIDATES"] = min(result["MAX_CANDIDATES"], n_nodes - 1)
    if solver == "LKH":
        patch_c, patch_a = PATCH_PROFILES[result["PATCH_PROFILE"]]
        # These profiles already satisfy LKH's ReadProblem.c normalization.
        result["PATCHING_C"] = min(patch_c, result["MOVE_TYPE"])
        result["PATCHING_A"] = patch_a
    return result


def configuration_space(solver):
    """Construct with the public ConfigSpace API used by pinned SMAC 2.4.1."""
    from ConfigSpace import Categorical, ConfigurationSpace, Float

    base = base_configuration(solver)
    space = ConfigurationSpace(seed=20261105)
    for name, values in DOMAINS[solver].items():
        if solver == "MAOS" and name == "Cd":
            hyperparameter = Float(name, bounds=(0.5, 2.0), default=base[name])
        else:
            hyperparameter = Categorical(name, items=values, default=base[name])
        space.add(hyperparameter)
    return space


def space_specification():
    return {"schema_version": "srs_configuration_spaces_v1", "base_configurations": BASE_CONFIGURATIONS,
            "domains": DOMAINS, "patch_profiles": {k: list(v) for k, v in PATCH_PROFILES.items()},
            "continuous_parameters": ["MAOS.Cd"],
            "instance_normalization": "EAX depth/MAOS Knni/LKH MAX_CANDIDATES clipped to n-1; requested and effective recorded separately",
            "fixed_controls": {"EAX": {"trials": 1, "generations": 100},
                               "MAOS": {"recipe": "STD_PRB_3Opt_REAX", "duplication": 1, "history": False},
                               "LKH": {"candidate_type": "ALPHA", "precision": 100, "runs": 10,
                                       "STOP_AT_OPTIMUM": "NO"},
                               "CLK": {"native_repetition_policy": "one native invocation; no external restarts"},
                               "CONCORDE": {"lp_threads": 1, "reference_tour_or_bound": False}}}
