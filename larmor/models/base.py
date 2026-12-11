"""Model registry: every lineshape model LARMOR can fit, self-describing.

A model declares its parameters (name, short key for lmfit, default, unit,
human description) and how to render itself on a ppm axis. The app UI, the
fit engine, and the constraint translator all read this registry -- adding a
new model in Python makes it appear everywhere, including the "add site"
buttons in the app.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class ParamDef:
    name: str          # recipe/JSON name, e.g. "isotropic_chemical_shift_ppm"
    key: str           # short lmfit-safe key, e.g. "pos"
    default: float
    unit: str = ""
    description: str = ""
    min: float | None = None
    max: float | None = None
    vary: bool = True
    #: held at ``default`` unless the user frees it (dmfit's greyed CzSimple
    #: Lb): the table shows it as a held cell, and a fit report does not list
    #: it as a user constraint (paramstatus kind 'default'). Implies vary=False.
    default_fixed: bool = False

    def __post_init__(self):
        if self.default_fixed and self.vary:
            raise ValueError(
                f"ParamDef {self.name!r}: default_fixed=True requires vary=False")


@dataclass(frozen=True)
class SimContext:
    """Everything a model needs to know about the experiment."""

    nucleus: str
    larmor_MHz: float
    spin_rate_Hz: float
    x_ppm: np.ndarray           # ascending axis the site must be rendered on
    #: (lo, hi) ppm of the DATA window the simulation windows are sized from
    #: (site_sim_half_width); None = the ends of x_ppm. The fit's
    #: window-restricted context sets it to the full axis, so the solver and
    #: the returned curve use the same kernel.
    window_ppm: tuple | None = None


#: simulation windows (single-site patterns, full-window kernels) are centred
#: on 0 ppm with this many data spans on each side (site_sim_half_width)
SITE_WINDOW_SPANS = 1.25


def site_data_window(ctx: "SimContext") -> tuple[float, float]:
    """(lo, hi) of the data window ``ctx`` stands for."""
    if ctx.window_ppm is not None:
        lo, hi = (float(v) for v in ctx.window_ppm)
    else:
        x = np.asarray(ctx.x_ppm, float)
        lo, hi = float(x.min()), float(x.max())
    return min(lo, hi), max(lo, hi)


def site_sim_half_width(ctx: "SimContext") -> float:
    """Half-width W (ppm) of the simulation window [-W, W] of a pattern
    simulated at delta_iso = 0 and translated to its position.

    The translated pattern is read at x - delta_iso for every data point x,
    so the window must hold [lo - delta_iso, hi - delta_iso]: with W = 1.25
    data spans it does for any delta_iso within a quarter span of the data
    window. Until 0.17 the simulation window WAS the data window, which holds
    0 ppm only by accident: a 207Pb site at 1500 ppm on a 1000-2000 ppm axis, a
    19F line at -120 ppm or a carbonyl manifold rendered as zero or cut
    (paper/measurements/audit20, findings 03#0, 04#1, 06#0)."""
    lo, hi = site_data_window(ctx)
    return SITE_WINDOW_SPANS * max(hi - lo, 1e-6)


@dataclass(frozen=True)
class Model:
    name: str                       # registry key, e.g. "czjzek"
    label: str                      # human name for the UI
    description: str
    params: tuple[ParamDef, ...]
    render: Callable[[dict, SimContext], np.ndarray]  # values-by-name -> y
    needs_quadrupolar: bool = False  # UI hint: only offer for I > 1/2

    @property
    def param_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.params)

    def key_of(self, param_name: str) -> str:
        for p in self.params:
            if p.name == param_name:
                return p.key
        raise KeyError(f"{self.name} has no parameter {param_name!r}")

    def defaults(self) -> dict:
        """Fresh recipe-style params dict for a new site of this model."""
        from larmor.recipe import Param

        return {p.name: Param(p.default, vary=p.vary, min=p.min, max=p.max)
                for p in self.params}


REGISTRY: dict[str, Model] = {}


def register(model: Model) -> Model:
    REGISTRY[model.name] = model
    return model


def get(name: str) -> Model:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown site model {name!r} (available: {sorted(REGISTRY)})") from None


def describe_all() -> list[dict]:
    """JSON-friendly registry dump for the app UI."""
    return [
        {
            "name": m.name,
            "label": m.label,
            "description": m.description,
            "needs_quadrupolar": m.needs_quadrupolar,
            "params": [
                {"name": p.name, "key": p.key, "default": p.default,
                 "unit": p.unit, "description": p.description,
                 "min": p.min, "max": p.max, "vary": p.vary,
                 "default_fixed": p.default_fixed}
                for p in m.params
            ],
        }
        for m in REGISTRY.values()
    ]
