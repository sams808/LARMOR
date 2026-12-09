"""after f915225 (nmrglue remove_digital_filter
truncate=False) every signal at a NEGATIVE offset from the carrier carries an
extra constant phase of 360 deg x frac(GRPDLY).

Cause: nmrglue's rm_dig_filter shifts the FID with proc_base.fsh2, whose phase
ramp exp(-2 pi i GRPDLY k / N) runs over k = 0..N-1 without centring. For a
non-integer GRPDLY the bins k >= N/2 (negative frequencies) differ from the
centred ramp by exp(2 pi i GRPDLY), i.e. a step of 360 frac(GRPDLY) at the
carrier. Measured (defects_curves.py, probe in the README): GRPDLY 68.0127
(the shipped 3620/3616 value) +4.6 deg, 67.997 -1.06 deg, 67.25 +90 deg,
67.5 -180 deg on the negative side; 0.0-0.8 deg on the positive side.

Outside reference: the physics of the DSP delay. The synthetic FID is a zero-
phase Lorentzian delayed by exactly GRPDLY samples (linear phase in the
frequency domain, as bug_grpdly_synthetic.py builds it), so after a correct
removal the phase at the line, evaluated by the DTFT at the line's own
frequency, is 0 on both sides of the carrier.
"""
import shutil
from pathlib import Path

import numpy as np
import pytest

from larmor.io import bruker

SW_Hz, SFO1_MHz, TD = 59523.8095238095, 160.461579, 1024


def _make(expno: Path, grpdly: float, f0_Hz: float):
    n_long = 8 * TD
    t = np.arange(n_long) / SW_Hz
    sig = np.exp(2j * np.pi * f0_Hz * t - t / 2e-3)
    f = np.fft.fftfreq(n_long, 1.0 / SW_Hz)
    data = np.fft.ifft(np.fft.fft(sig) * np.exp(-2j * np.pi * f * grpdly / SW_Hz))[:TD] * 1e6
    if expno.exists():
        shutil.rmtree(expno)
    (expno / "pdata" / "1").mkdir(parents=True)
    acq = {"TD": 2 * TD, "SW_h": SW_Hz, "SFO1": SFO1_MHz, "BF1": SFO1_MHz, "O1": 0.0,
           "GRPDLY": grpdly, "DECIM": 336, "DSPFVS": 20, "BYTORDA": 0, "DTYPA": 0,
           "AQ_mod": 3, "NC": 0, "NUC1": "<11B>", "PARMODE": 0, "SW": SW_Hz / SFO1_MHz,
           "PULPROG": "<zg>", "NS": 1}
    txt = ["##TITLE= synthetic", "##JCAMPDX= 5.0"] + [f"##${k}= {v}" for k, v in acq.items()]
    (expno / "acqus").write_text("\n".join(txt + ["##END="]) + "\n")
    inter = np.empty(2 * TD, "<i4")
    inter[0::2] = np.round(data.real)
    inter[1::2] = np.round(data.imag)
    inter.tofile(expno / "fid")
    (expno / "pdata" / "1" / "title").write_text("synthetic\n")


@pytest.mark.parametrize("grpdly", [67.5, 67.25, 68.0127258300781])
@pytest.mark.parametrize("f_over_sw", [-0.3, -0.05, 0.05, 0.3])
def test_phase_zero_on_both_sides_of_the_carrier(tmp_path, grpdly, f_over_sw):
    ex = tmp_path / "1"
    _make(ex, grpdly, f_over_sw * SW_Hz)
    fid = np.asarray(bruker.read(str(ex / "fid")).data, complex)
    n = np.arange(fid.size)
    ph = np.degrees(np.angle(np.sum(fid * np.exp(-2j * np.pi * f_over_sw * n))))
    assert abs(ph) < 2.0, f"GRPDLY {grpdly}, line at {f_over_sw:+.2f} SW: phase {ph:+.2f} deg"
