"""NMR conversion calculators and the isotope/NMR-table backend."""
import numpy as np
import pytest

from larmor import convert as C
from larmor import nuclei as N


def test_chemical_shift():
    assert C.ppm_to_Hz(10.0, 156.0) == pytest.approx(1560.0)
    assert C.Hz_to_ppm(1560.0, 156.0) == pytest.approx(10.0)


def test_quadrupole():
    assert C.pq_from_cq_eta(5.0, 0.5) == pytest.approx(5.0 * np.sqrt(1 + 0.25 / 3))
    assert C.cq_from_pq_eta(C.pq_from_cq_eta(5.0, 0.7), 0.7) == pytest.approx(5.0)
    assert C.nu_q(5.0, 2.5) == pytest.approx(0.75)          # 3·5/(2·2.5·4)
    assert C.cq_from_nu_q(0.75, 2.5) == pytest.approx(5.0)
    # central-transition second-order shift is negative and scales as (PQ/ν0)²
    s1 = C.ct_second_order_shift_ppm(5.0, 2.5, 156.0)
    s2 = C.ct_second_order_shift_ppm(10.0, 2.5, 156.0)
    assert s1 < 0 and s2 == pytest.approx(4 * s1, rel=1e-6)


def test_dipolar_roundtrip_and_known_values():
    gH = N.GAMMA_1H
    d = C.dipolar_Hz(gH, gH, 1.5)
    assert d / 1e3 == pytest.approx(35.5, abs=0.5)          # ¹H-¹H @ 1.5 Å
    assert C.distance_from_dipolar(gH, gH, d) == pytest.approx(1.5, rel=1e-6)
    # scales as 1/r³
    assert C.dipolar_Hz(gH, gH, 3.0) == pytest.approx(d / 8.0, rel=1e-9)


def test_isotope_data_and_larmor():
    al = next(i for i in N.all_isotopes() if i.symbol == "27Al")
    assert al.spin == 2.5 and al.element == "Al"
    assert al.larmor_MHz(9.4) == pytest.approx(104.37, abs=0.05)
    assert al.larmor_from_1H(600.0) == pytest.approx(156.4, abs=0.2)
    assert N.b0_from_1H(500.0) == pytest.approx(11.74, abs=0.02)


def test_receptivity_is_the_iupac_2001_value():
    """Receptivity relative to 1H, D^p, as printed in IUPAC 2001 (Harris et
    al., Pure Appl. Chem. 73, 1795 (2001), Tables 1 and 2, three figures).
    It depends on the abundance: with mrsimulator's 2H 0.015 %, 13C 1.11 %
    and 33S 0.75 % the table showed 1.447e-6, 1.766e-4 and 1.70e-5."""
    iupac = {"2H": 1.11e-6, "13C": 1.70e-4, "14N": 1.00e-3, "11B": 0.132,
             "17O": 1.11e-5, "27Al": 0.207, "33S": 1.72e-5}
    iso = {i.symbol: i for i in N.all_isotopes()}
    for sym, dp in iupac.items():
        assert iso[sym].receptivity_1H == pytest.approx(dp, rel=5e-3), sym


def test_nmr_table_layout():
    # every symbol in the grid is a known element
    grid = {s for row in N.PERIODIC_ROWS for s in row if s}
    assert grid <= set(N.ELEMENT_NAME)
    assert {"H", "Al", "Cl", "Pb"} <= grid
    # the primary isotope of chlorine is the most receptive one, 35Cl
    assert N.primary_isotope("Cl").symbol == "35Cl"
    assert N.primary_isotope("H").symbol == "1H"


def test_measure_region():
    from larmor import measure as M
    x = np.linspace(-50, 50, 4000)
    g = lambda c, w, a: a * np.exp(-4 * np.log(2) * ((x - c) / w) ** 2)
    y = g(0, 6, 1.0) + g(20, 6, 0.5)
    assert M.fwhm(x, y, (10, -10)) == pytest.approx(6.0, abs=0.05)
    assert M.centre_of_mass(x, y, (10, -10)) == pytest.approx(0.0, abs=0.1)
    rows = M.integrate_regions(x, y, [(10, -10), (30, 10)])
    assert rows[0]["percent"] == pytest.approx(66.7, abs=0.5)
    assert rows[1]["percent"] == pytest.approx(33.3, abs=0.5)


def test_measure_fwhm_and_centre_against_analytic_lines():
    """A Lorentzian of FWHM 4 read in a +-1 FWHM region is 4 wide (the old
    region-minimum baseline read 18 % narrow), and the centre of a Gaussian
    at 10 ppm with S/N 100 noise in the region -20 .. 80 ppm is 10 ppm (the
    old noise pedestal pulled it 2.3 ppm towards the region's middle);
    finding 07#2 / 07#4 of paper/measurements/audit20."""
    from larmor import measure as M
    x = np.linspace(-50.0, 100.0, 15001)
    lor = 1.0 / (1.0 + ((x - 5.0) / 2.0) ** 2)
    assert M.fwhm(x, lor, (1.0, 9.0)) == pytest.approx(4.0, abs=0.01)
    rng = np.random.default_rng(7)
    shifts = []
    for _ in range(20):
        y = np.exp(-4 * np.log(2) * ((x - 10.0) / 6.0) ** 2) + rng.normal(0.0, 0.01, x.size)
        shifts.append(M.centre_of_mass(x, y, (-20.0, 80.0)) - 10.0)
    assert abs(np.mean(shifts)) < 0.1 and np.max(np.abs(shifts)) < 0.6


def test_measure_region_between_two_points_is_zero_not_a_crash():
    """The Integrals dialog seeds its first region from a view range pyqtgraph
    has not auto-ranged yet (0.4…0.6 ppm); on a ~1 ppm/point 27Al 1r that
    region holds no sample and centre_of_mass raised on an empty slice, so
    the dialog never opened. Every measurement must answer 0 for it."""
    from larmor import measure as M
    x = np.linspace(-1000.0, 1000.0, 2048)          # 0.98 ppm per point
    y = np.exp(-((x - 60.0) / 20.0) ** 2)
    dx = x[1] - x[0]
    region = (x[1024] + 0.2 * dx, x[1024] + 0.8 * dx)   # strictly between two samples
    assert not ((x >= region[0]) & (x <= region[1])).any()   # the premise: an empty slice
    assert M.centre_of_mass(x, y, region) == 0.0
    assert M.integrate(x, y, region) == 0.0
    assert M.fwhm(x, y, region) == 0.0
    rows = M.integrate_regions(x, y, [region])
    assert rows[0]["percent"] == 0.0 and rows[0]["centre"] == 0.0
