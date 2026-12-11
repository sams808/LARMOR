"""NMR conversion calculators (ssNake Utilities parity): chemical shift,
quadrupole coupling, and dipolar distance. Pure, tested physics.

Units: gyromagnetic ratios in MHz/T (mrsimulator convention), Cq/PQ in MHz,
distances in angstrom, fields in MHz (¹H) or Tesla.
"""
from __future__ import annotations

import numpy as np

MU0_4PI = 1.0e-7                     # T·m/A
HBAR = 1.054571817e-34              # J·s


# ---------------------------------------------------------------- chemical shift
def mrsim_axis_ppm(dim, larmor_MHz: float) -> np.ndarray:
    """Coordinates of a simulated mrsimulator / csdmpy dimension on the DATA's
    ppm scale: offset in Hz divided by the spectrometer frequency.

    mrsimulator computes every frequency with nu0 = gamma * B0, and LARMOR sets
    B0 so that nu0 equals the spectrometer frequency SF (``larmor_MHz``): a
    shielding of zeta ppm becomes zeta * SF Hz and the second-order shift uses
    SF (measured to 0.02 %, paper/measurements/audit20/fix/h2_probe.py). Its
    own ppm coordinates, however, divide by the IUPAC reference frequency of
    the isotope (csdmpy's origin_offset), which differs from gamma * B0 by the
    absolute shielding of the reference compound: 0.08 % for 27Al, 0.56 % for
    119Sn, 1.4 % for 207Pb. Reading those ppm values directly stretched every
    offset from delta_iso (sideband spacing, CSA span, quadrupolar shift and
    width) by that ratio until 0.17.
    """
    c = dim.coordinates
    if str(c.unit) == "ppm":
        hz = np.asarray(c.value, float) * float(dim.origin_offset.to("Hz").value) * 1e-6
    else:
        hz = np.asarray(c.to("Hz").value, float)
    return hz / float(larmor_MHz)


def ppm_to_Hz(ppm: float, sfo_MHz: float) -> float:
    return ppm * sfo_MHz            # sfo in MHz, ppm·MHz = Hz


def Hz_to_ppm(Hz: float, sfo_MHz: float) -> float:
    return Hz / sfo_MHz if sfo_MHz else 0.0


# ---------------------------------------------------------------- quadrupole
def pq_from_cq_eta(cq_MHz: float, eta: float) -> float:
    """Quadrupolar product PQ = SOQE = Cq·√(1 + η²/3) (MHz)."""
    return cq_MHz * np.sqrt(1.0 + eta ** 2 / 3.0)


def cq_from_pq_eta(pq_MHz: float, eta: float) -> float:
    return pq_MHz / np.sqrt(1.0 + eta ** 2 / 3.0)


def nu_q(cq_MHz: float, spin: float) -> float:
    """First-order quadrupolar frequency νQ = 3Cq / [2I(2I−1)] (MHz)."""
    I = spin
    denom = 2.0 * I * (2.0 * I - 1.0)
    return 3.0 * cq_MHz / denom if denom else 0.0


def cq_from_nu_q(nu_q_MHz: float, spin: float) -> float:
    I = spin
    return nu_q_MHz * 2.0 * I * (2.0 * I - 1.0) / 3.0


def ct_second_order_shift_ppm(pq_MHz: float, spin: float, larmor_MHz: float
                              ) -> float:
    """Isotropic second-order quadrupolar shift of the central transition (ppm),
    δ₂ = −(3/40)·[I(I+1)−3/4]/[I²(2I−1)²]·(PQ/ν₀)²·1e6. Always negative."""
    I = spin
    coeff = (I * (I + 1.0) - 0.75) / (I ** 2 * (2.0 * I - 1.0) ** 2)
    return -(3.0 / 40.0) * coeff * (pq_MHz / larmor_MHz) ** 2 * 1e6


def cq_from_efg(vzz_au: float, quad_moment_barn: float) -> float:
    """Cq (MHz) from an EFG Vzz (atomic units) and the nuclear Q (barn):
    Cq = e·Q·Vzz/h = 234.964778 · Q(barn) · Vzz(a.u.)  [MHz] (CODATA 2018
    e, h and the atomic unit of field gradient E_h/(e a0^2))."""
    return 234.9647782 * quad_moment_barn * vzz_au


# ---------------------------------------------------------------- dipolar
def _gamma_rad(g_MHz_per_T: float) -> float:
    return g_MHz_per_T * 2.0 * np.pi * 1.0e6      # rad·s⁻¹·T⁻¹


def dipolar_Hz(g1_MHz_T: float, g2_MHz_T: float, r_angstrom: float) -> float:
    """Dipolar coupling constant b/2π (Hz) between two nuclei r Å apart:
    d = (μ0/4π)·γ1·γ2·ħ / r³, in Hz."""
    if r_angstrom <= 0:
        return 0.0
    g1, g2 = _gamma_rad(g1_MHz_T), _gamma_rad(g2_MHz_T)
    r = r_angstrom * 1.0e-10
    d_rad = MU0_4PI * g1 * g2 * HBAR / r ** 3      # rad/s
    return d_rad / (2.0 * np.pi)


def distance_from_dipolar(g1_MHz_T: float, g2_MHz_T: float, d_Hz: float
                          ) -> float:
    """Internuclear distance (Å) from a dipolar coupling |d| (Hz)."""
    if d_Hz == 0:
        return float("inf")
    g1, g2 = _gamma_rad(g1_MHz_T), _gamma_rad(g2_MHz_T)
    r3 = MU0_4PI * abs(g1 * g2) * HBAR / (2.0 * np.pi * abs(d_Hz))
    return (r3 ** (1.0 / 3.0)) / 1.0e-10


# ---------------------------------------------------------------- CSA conventions
def csa_principal_from_haeberlen(diso_ppm: float, zeta_ppm: float,
                                 eta: float) -> tuple[float, float, float]:
    """Shift principal components (δ11 ≥ δ22 ≥ δ33) from LARMOR's Haeberlen
    parameters, where ``zeta_ppm`` is the SHIELDING anisotropy the csa_mas
    model stores (shift anisotropy δzz − δiso = −ζ)."""
    z, e = float(zeta_ppm), float(eta)
    comps = [diso_ppm + z * (1.0 + e) / 2.0, diso_ppm + z * (1.0 - e) / 2.0,
             diso_ppm - z]
    d11, d22, d33 = sorted(comps, reverse=True)
    return float(d11), float(d22), float(d33)


def csa_haeberlen_from_principal(d11: float, d22: float, d33: float
                                 ) -> tuple[float, float, float]:
    """(δiso, ζ_shielding, η) from three principal shift components, with the
    Haeberlen ordering |δzz−δiso| ≥ |δxx−δiso| ≥ |δyy−δiso| and
    η = (δyy − δxx)/(δzz − δiso) ∈ [0, 1]."""
    diso = (d11 + d22 + d33) / 3.0
    zz, xx, yy = sorted((d11, d22, d33), key=lambda d: abs(d - diso),
                        reverse=True)
    daniso = zz - diso
    eta = (yy - xx) / daniso if daniso else 0.0
    return float(diso), float(-daniso), float(min(max(eta, 0.0), 1.0))


def csa_span_skew(d11: float, d22: float, d33: float) -> tuple[float, float]:
    """Herzfeld–Berger span Ω = δ11 − δ33 and skew κ = 3(δ22 − δiso)/Ω."""
    d11, d22, d33 = sorted((d11, d22, d33), reverse=True)
    span = d11 - d33
    diso = (d11 + d22 + d33) / 3.0
    return float(span), float(3.0 * (d22 - diso) / span if span else 0.0)


def csa_principal_from_span_skew(diso_ppm: float, span_ppm: float,
                                 skew: float) -> tuple[float, float, float]:
    """Inverse of csa_span_skew (κ clipped to [−1, 1], Ω ≥ 0)."""
    span = abs(float(span_ppm))
    skew = min(max(float(skew), -1.0), 1.0)
    d22 = diso_ppm + skew * span / 3.0
    rest = 3.0 * diso_ppm - d22
    return float((rest + span) / 2.0), float(d22), float((rest - span) / 2.0)

