"""Per-site relaxation: slice amplitudes on fixed lineshapes, then T1.

Two overlapping Gaussian lines recover with T1 = 0.2 s and 1.5 s; the slices
are the analytic inversion-recovery amplitudes 1 - 2 exp(-t / T1) times the
lines, plus noise. The amplitudes must come back signed and the fitted T1
must be the generating ones. Non-negative least squares (before 0.17)
clipped the inverted slices to zero and returned T1 1.7-2.7 times too long
(findings 17#3 / 18#1 of paper/measurements/audit20).
"""
import numpy as np
import pytest

from larmor.recipe import Param, Recipe, SiteModel
from larmor.series import fit_series, fit_slice_amplitudes


def _g(label, pos, w):
    return SiteModel(model="gauss_lor", label=label, params={
        "isotropic_chemical_shift_ppm": Param(pos), "shift_fwhm_ppm": Param(w),
        "amplitude": Param(1.0), "gl": Param(1.0)})


def test_per_site_inversion_recovery_recovers_both_t1():
    rec = Recipe(nucleus="27Al", larmor_frequency_MHz=130.318, spin_rate_Hz=0.0,
                 sites=[_g("A", 10.0, 8.0), _g("B", 18.0, 8.0)])
    ppm = np.linspace(-40.0, 70.0, 1101)
    t = np.array([0.005, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0, 6.0, 12.0])
    t1 = (0.2, 1.5)
    shape = [np.exp(-4 * np.log(2) * ((ppm - c) / 8.0) ** 2) for c in (10.0, 18.0)]
    rng = np.random.default_rng(3)
    slices = np.array([sum((1 - 2 * np.exp(-tk / T)) * s for T, s in zip(t1, shape))
                       + rng.normal(0, 0.005, ppm.size) for tk in t])
    amps = fit_slice_amplitudes(rec, ppm, slices)
    for i, T in enumerate(t1):
        assert amps[0, i] == pytest.approx(1 - 2 * np.exp(-t[0] / T), abs=0.02)
        out, _ = fit_series(t, amps[:, i], kind="invrec")
        assert out.params["tau"].value == pytest.approx(T, rel=0.05)
