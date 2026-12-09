"""the `amorphous`
line broadening lb (line_fwhm_ppm; a Lorentzian at gl = 0, help/lineshapes.md
"Amorphous") must broaden the line as a Lorentzian of that FWHM. Fails on
ci-0.17-dev b7cfe38 for two reasons, both in `_broaden_shift_pv` /
`_lorentz_convolve`:

1. The Lorentzian is applied only when its FWHM exceeds half a kernel point
   (`if l_fwhm > 0.5 * dppm`) of the 150 kHz / 2048-point kernel axis: 0.228 ppm
   for 11B at 160.46 MHz, 0.281 ppm for 27Al at 130.32 MHz. Below that lb does
   nothing (zero Jacobian column; larmor.fit holds it as inert) and at the
   threshold the line jumps. The shipped 11B example carries lb 0.138 and 0.074 ppm
   on its two amorphous sites: both free, neither changes the model
   (smallcq_models/out/explore.log).
2. Above the threshold the Lorentzian is sampled at kernel points and truncated at
   +-20 HWHM, then renormalised: 3.2 % of its area moves from the tails into the
   core. Measured (smallcq_models notes): for a Gaussian dCS of 3.4 ppm and lb 0.15
   ppm the peak drops by 1.5 % instead of the Voigt's 4.0 %.

Independent check: with a near-delta quadrupolar part (C_Q 0.05 MHz, second-order
width < 1e-3 ppm) the line is a Voigt profile, Gaussian FWHM dCS x Lorentzian FWHM
lb. The peak/area ratio relative to lb = 0 must equal
voigt_profile(0, s, lb/2) / voigt_profile(0, s, 0) (scipy), s = dCS / 2.3548.
"""
import numpy as np
import pytest

NU0, MAS = 160.4606499, 20000.0          # the shipped 11B example


@pytest.mark.slow
@pytest.mark.parametrize("dcs", [1.0, 3.4])
@pytest.mark.parametrize("lb", [0.08, 0.15, 0.3])
def test_amorphous_lorentzian_lb_follows_the_voigt_peak(lb, dcs):
    from scipy.special import voigt_profile
    from larmor.models import base
    from larmor.models.base import SimContext
    x = np.arange(-60.0, 60.0, 0.0905736)       # the example's spacing; tails inside
    ctx = SimContext(nucleus="11B", larmor_MHz=NU0, spin_rate_Hz=MAS, x_ppm=x)
    v = dict(isotropic_chemical_shift_ppm=0.0, Cq_MHz=0.05, eta=0.0, Cq_fwhm_MHz=0.0,
             eta_fwhm=0.0, shift_fwhm_ppm=dcs, line_fwhm_ppm=0.0, gl=0.0, amplitude=1.0)
    m = base.get("amorphous")
    y0 = m.render(v, ctx)
    y1 = m.render(dict(v, line_fwhm_ppm=lb), ctx)
    drop_larmor = 1.0 - (y1.max() / y1.sum()) / (y0.max() / y0.sum())
    s = dcs / 2.3548200450309493
    drop_exact = 1.0 - voigt_profile(0.0, s, lb / 2) / voigt_profile(0.0, s, 0.0)
    # 10 % of the drop: room for the Lorentzian tails beyond the +-60 ppm axis
    # (<= 0.3 % of the area at lb 0.3) and for the peak sampling
    assert drop_larmor == pytest.approx(drop_exact, rel=0.10), (
        f"peak/area drop {drop_larmor:.4f}, Voigt {drop_exact:.4f}")
