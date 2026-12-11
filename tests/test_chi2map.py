"""χ² surface over a parameter pair: the minimum sits at the fitted values."""
import numpy as np
import pytest

from larmor.recipe import Recipe, SiteModel, Param
from larmor import engine, chi2map


def _recipe_and_data():
    x = np.linspace(-20, 60, 400)
    rec = Recipe(nucleus="11B", larmor_frequency_MHz=160.0, sites=[
        SiteModel(model="gauss_lor", label="A", params={
            "isotropic_chemical_shift_ppm": Param(15.0, min=-10, max=40),
            "shift_fwhm_ppm": Param(6.0, min=0.1),
            "amplitude": Param(100.0, min=0),
            "gl": Param(1.0, vary=False)})])
    _, m, _ = engine.simulate(rec, exp_ppm=x)
    return rec, x, m


def test_varying_params_excludes_fixed_and_gl():
    rec, _, _ = _recipe_and_data()
    params = chi2map.varying_params(rec.to_dict())
    names = {pn for _, pn, _ in params}
    assert "isotropic_chemical_shift_ppm" in names
    assert "gl" not in names                         # fixed / mix excluded


def test_chi2_minimum_is_at_the_fitted_values():
    rec, x, m = _recipe_and_data()
    A, B, Z, (a0, b0) = chi2map.chi2_surface(
        rec.to_dict(), x, m, (40.0, -20.0),
        axis_a=(0, "isotropic_chemical_shift_ppm"),
        axis_b=(0, "shift_fwhm_ppm"), n=11)
    ib, ia = np.unravel_index(np.argmin(Z), Z.shape)
    # the χ² minimum is at (or adjacent to) the centre = the fitted values
    assert abs(A[ia] - a0) <= (A[1] - A[0]) + 1e-9
    assert abs(B[ib] - b0) <= (B[1] - B[0]) + 1e-9
    assert Z.min() < Z.max()                         # a real surface


def _two_lines(expr_amp=None):
    sites = [
        SiteModel(model="gauss_lor", label="A", params={
            "isotropic_chemical_shift_ppm": Param(15.0, min=-10, max=40),
            "shift_fwhm_ppm": Param(6.0, min=0.1),
            "amplitude": Param(100.0, min=0),
            "gl": Param(1.0, vary=False)}),
        SiteModel(model="gauss_lor", label="B", params={
            "isotropic_chemical_shift_ppm": Param(35.0, min=-10, max=60),
            "shift_fwhm_ppm": Param(5.0, min=0.1),
            "amplitude": Param(50.0, min=0, expr=expr_amp),
            "gl": Param(1.0, vary=False)})]
    return Recipe(nucleus="11B", larmor_frequency_MHz=160.0, sites=sites)


def _chi2_by_hand(values, x, data, mask):
    """Sum of squares over `mask` with the site values set by hand."""
    rec = _two_lines()
    for (i, pn), v in values.items():
        rec.sites[i].params[pn].value = v
    _, m, _ = engine.simulate(rec, exp_ppm=x)
    return float(np.sum((m[mask] - data[mask]) ** 2))


def test_a_linked_parameter_follows_the_scanned_one():
    """s1.amplitude = 0.5 * s0.amplitude: every grid point is the chi2 with
    the link applied (audit20 08#9: the map held s1.amplitude at 50)."""
    x = np.linspace(-20, 60, 400)
    rng = np.random.default_rng(4)
    _, data, _ = engine.simulate(_two_lines(), exp_ppm=x)
    data = data + rng.normal(0, 0.5, x.size)
    rec = _two_lines("0.5 * s0.amplitude")
    A, B, Z, _ = chi2map.chi2_surface(
        rec.to_dict(), x, data, (60.0, -20.0),
        axis_a=(0, "amplitude"), axis_b=(0, "isotropic_chemical_shift_ppm"), n=5)
    mask = np.ones(x.size, bool)
    for ib in (0, 2, 4):
        for ia in (0, 2, 4):
            want = _chi2_by_hand({(0, "amplitude"): A[ia], (1, "amplitude"): 0.5 * A[ia],
                                  (0, "isotropic_chemical_shift_ppm"): B[ib]}, x, data, mask)
            assert Z[ib, ia] == pytest.approx(want, rel=1e-10)
    # the recipe passed in is left as it was
    assert rec.sites[0].params["amplitude"].value == 100.0


def test_the_map_sums_over_the_fit_zones_and_step():
    """Zones that leave out an unmodelled peak, every 2nd point: the map is
    the sum over the zone points, every 2nd from the lowest ppm."""
    x = np.linspace(-20, 60, 401)
    rec = _two_lines()
    _, data, _ = engine.simulate(rec, exp_ppm=x)
    data = data + 80.0 * np.exp(-0.5 * ((x + 10.0) / 2.0) ** 2)   # not in the model
    rec.fit_zones = [(45.0, 5.0)]
    rec.fit_every = 2
    A, B, Z, (a0, b0) = chi2map.chi2_surface(
        rec.to_dict(), x, data, (60.0, -20.0),
        axis_a=(0, "isotropic_chemical_shift_ppm"), axis_b=(1, "amplitude"), n=5)
    idx = np.flatnonzero((x >= 5.0) & (x <= 45.0))
    idx = idx[np.argsort(x[idx], kind="stable")][::2]
    mask = np.zeros(x.size, bool)
    mask[idx] = True
    assert Z[2, 2] == pytest.approx(0.0, abs=1e-12)        # the model is exact there
    want = _chi2_by_hand({(0, "isotropic_chemical_shift_ppm"): A[0],
                          (1, "amplitude"): B[4]}, x, data, mask)
    assert Z[4, 0] == pytest.approx(want, rel=1e-10)
