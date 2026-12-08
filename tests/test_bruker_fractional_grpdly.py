"""A fractional Bruker digital-filter delay (GRPDLY) is removed exactly.

Reference independent of LARMOR and nmrglue: an analytic zero-phase
Lorentzian line, delayed by GRPDLY points the way the DSP delays it (linear
phase exp(-2 pi i f GRPDLY / SW) in the frequency domain), written as a
minimal Bruker EXPNO (acqus + int32 fid). After filter removal and FT the
line's phase at its maximum must be ~0 deg wherever the line sits.

Before 0.17 the readers called nmrglue's remove_digital_filter with its
default truncate=True, which floors GRPDLY 67.997055 (the value of the shipped
examples/pCABS2-4/1118 11B dataset) to 67: -89.7 deg at +SW/4 and +89.7 deg
at -SW/4, a first-order phase of about 360 deg across the spectral width.
Found by comparison with ssNake 1.7-dev.
"""
import numpy as np
import pytest

SW_Hz, SFO1_MHz, TD_COMPLEX = 59523.8095238095, 160.461579, 1024


def _write_expno(expno, grpdly, f0_Hz):
    n_long = 8 * TD_COMPLEX
    t_s = np.arange(n_long) / SW_Hz
    sig = np.exp(2j * np.pi * f0_Hz * t_s - t_s / 2e-3)            # phase 0 at t = 0
    f = np.fft.fftfreq(n_long, 1.0 / SW_Hz)
    data = np.fft.ifft(np.fft.fft(sig) * np.exp(-2j * np.pi * f * grpdly / SW_Hz))
    data = data[:TD_COMPLEX] * 1e6
    expno.mkdir(parents=True)
    acq = {"TD": 2 * TD_COMPLEX, "SW_h": SW_Hz, "SFO1": SFO1_MHz, "BF1": SFO1_MHz,
           "O1": 0.0, "GRPDLY": grpdly, "DECIM": 336, "DSPFVS": 20, "BYTORDA": 0,
           "DTYPA": 0, "AQ_mod": 3, "NC": 0, "NUC1": "<11B>", "PARMODE": 0,
           "SW": SW_Hz / SFO1_MHz, "PULPROG": "<zg>", "NS": 1}
    lines = ["##TITLE= synthetic", "##JCAMPDX= 5.0"]
    lines += [f"##${k}= {v}" for k, v in acq.items()] + ["##END="]
    (expno / "acqus").write_text("\n".join(lines) + "\n")
    inter = np.empty(2 * TD_COMPLEX, "<i4")
    inter[0::2] = np.round(data.real)
    inter[1::2] = np.round(data.imag)
    inter.tofile(expno / "fid")
    (expno / "pdata" / "1").mkdir(parents=True)
    (expno / "pdata" / "1" / "title").write_text("synthetic\n")


def _phase_at_max_deg(fid):
    sp = np.fft.fft(np.pad(fid, (0, 8 * TD_COMPLEX - fid.size)))
    return float(np.degrees(np.angle(sp[int(np.argmax(np.abs(sp)))])))


@pytest.mark.parametrize("grpdly", [67.997055, 68.003174, 68.0])
@pytest.mark.parametrize("f0_frac", [0.25, -0.25])
def test_fractional_group_delay_leaves_no_first_order_phase(tmp_path, grpdly, f0_frac):
    from larmor import processing as proc
    from larmor.io import bruker

    ex = tmp_path / "1"
    _write_expno(ex, grpdly, f0_frac * SW_Hz)
    for fid in (np.asarray(bruker.read(str(ex / "fid")).data, complex),
                proc.from_bruker_fid(str(ex)).y):
        # 2 deg covers the peak falling between grid points (measured <= 1.2 deg)
        assert abs(_phase_at_max_deg(fid)) < 2.0
