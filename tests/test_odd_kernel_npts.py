"""A Czjzek line must not move when the
full-window kernel happens to get an odd number of points.

Found 2026-12-08 by paper/measurements/why_not_mrsim (binning_check.py, larmor_odd_npts_check.py):
mrsimulator 1.0.0 reports the coordinates of an N-point spectral dimension as
(arange(N) - N//2) * sw/N + offset, but for ODD N it bins every frequency half a point above
those coordinates (a 0 ppm delta on a 63-point axis has its intensity-weighted mean at +0.500
step for every sub-point position; on a 64-point axis at 0.000). larmor builds the
full-window kernel on npts = int(2048 * max(1, sw / 150 kHz)) points (models/quadrupolar.py
_kernel_for, _render_amorphous; engine.make_context for the axis), which is odd for about half
of the data spans above 120 kHz, and uses the N//2 coordinates (engine.kernel_axis_ppm), so
every line rendered there sits half a kernel point high (0.28 ppm for 27Al at 130 MHz).

Independent of LARMOR: the check is an invariance (the physical line cannot depend on the
parity of an internal grid), and the size of the effect matches mrsimulator's own half-point
offset measured on a plain Simulator run.

Measured at b7cfe38 (larmor_odd_npts_check.py): centroids 0.052 / 0.064 ppm (npts 2050 / 2052)
and 0.308 / 0.289 ppm (npts 2051 / 2053): odd - even = +0.240 ppm; kernel step 0.562 ppm.
This test fails today.
"""
import numpy as np
import pytest

L_MHZ = 130.32296462


def _centroid(npts_target):
    from larmor import engine
    from larmor.recipe import Param, Recipe, SiteModel
    need = npts_target * engine.KERNEL_MIN_SW_HZ / engine.KERNEL_SETTINGS["npts"] + 10.0
    span = need / (2.0 * engine.KERNEL_SPAN_MARGIN * L_MHZ)
    x = np.linspace(30.0 - span / 2, 30.0 + span / 2, 4096)
    rec = Recipe(nucleus="27Al", larmor_frequency_MHz=L_MHZ, spin_rate_Hz=26000.0, sites=[
        SiteModel(model="czjzek", label="t", params={
            "isotropic_chemical_shift_ppm": Param(50.0), "sigma_Cq_MHz": Param(3.0),
            "shift_fwhm_ppm": Param(5.0), "amplitude": Param(1.0)})])
    xs, tot, _ = engine.simulate(rec, exp_ppm=x)
    xs, y = np.asarray(xs, float), np.asarray(tot, float)
    sel = (xs > -150) & (xs < 150)
    return float(np.sum(xs[sel] * y[sel]) / np.sum(y[sel]))


@pytest.mark.slow
def test_line_position_does_not_depend_on_kernel_parity():
    even = _centroid(2050)
    odd = _centroid(2051)
    # two even spans differ by 0.012 ppm (2050 vs 2052); half a kernel point is 0.28 ppm
    assert abs(odd - even) < 0.05, (even, odd)


def test_mrsimulator_odd_axis_offset_is_what_the_fix_assumes():
    """Documents the upstream behaviour the fix relies on (plain mrsimulator, no LARMOR)."""
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import BlochDecayCTSpectrum
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator
    sf, step = 160.460649890015, 0.0906
    b0 = sf * 1e6 / float(Isotope(symbol="11B").B0_to_ref_freq(1.0))
    systems = single_site_system_generator(isotope="11B", isotropic_chemical_shift=[0.0],
                                           quadrupolar={"Cq": [1.0], "eta": [0.0]}, abundance=[100.0])
    means = {}
    for n in (64, 63):
        sd = SpectralDimension(count=n, spectral_width=n * step * sf, reference_offset=-0.3 * step * sf)
        m = BlochDecayCTSpectrum(channels=["11B"], magnetic_flux_density=b0, spectral_dimensions=[sd])
        sim = Simulator(spin_systems=systems, methods=[m])
        sim.run()
        y = np.asarray(sim.methods[0].simulation.y[0].components[0].real, float)
        x = np.asarray(sim.methods[0].spectral_dimensions[0].coordinates_Hz(), float) / sf
        means[n] = float(np.sum(x * y) / np.sum(y)) / step
    assert abs(means[64]) < 1e-6
    assert abs(means[63] - 0.5) < 1e-6
