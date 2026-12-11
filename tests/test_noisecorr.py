"""larmor.noisecorr: noise correlation of processed spectra.

Every check is against something outside the module: closed-form sums
(AR(1), a rectangular and an exponential window), noise generated here by
the processing model itself (complex white noise x window, zero fill, FFT),
the least-squares sandwich covariance written out with numpy, and the
signal-free baseline of the shipped 27Al spectrum.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("LARMOR_NO_SESSION", "1")

from larmor import noisecorr as nc

ROOT = Path(__file__).resolve().parents[1]
AL27 = ROOT / "examples" / "pCABS2-4" / "3616"


def _processed_noise(rng, n, si, w):
    """The processing model, written independently of noisecorr: complex
    white noise on n FID points, times the window, zero-filled to si,
    Fourier transformed, real part."""
    z = np.zeros(si, complex)
    z[:n] = (rng.normal(size=n) + 1j * rng.normal(size=n)) * w
    return np.fft.fft(z).real


# ----------------------------------------------------------------- the ACF
def test_acf_and_inflation_of_an_ar1_sequence():
    """AR(1) x_i = phi x_{i-1} + e_i has rho(k) = phi^k, and
    1 + 2 sum_{k=1..K} phi^k in closed form."""
    phi, n = 0.8, 400_000
    rng = np.random.default_rng(1)
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    rho = nc.acf(x, 10)
    np.testing.assert_allclose(rho[:6], phi ** np.arange(6), atol=0.01)
    K = 10
    exact = 1 + 2 * phi * (1 - phi ** K) / (1 - phi)
    assert nc.inflation(phi ** np.arange(K + 1), K) == pytest.approx(np.sqrt(exact), rel=1e-12)
    rc = nc.residual_correlation(x, max_lag=K)
    assert rc.lag1 == pytest.approx(phi, abs=0.01)
    assert rc.f == pytest.approx(np.sqrt(exact), rel=0.02)
    assert rc.n_eff == pytest.approx(n / rc.f ** 2)


def test_white_noise_reads_uncorrelated():
    x = np.random.default_rng(2).normal(size=50_000)
    rc = nc.residual_correlation(x)
    assert abs(rc.lag1) < 0.02 and rc.f == pytest.approx(1.0, abs=0.05)
    assert "not independent" not in rc.text()


def test_residual_factor_follows_a_wide_noise_correlation():
    """EM 100 Hz at 3.05 Hz per point (4096 complex points zero-filled to
    16384): the noise ACF spans tens of points and the exact f is
    sqrt(SI w0^2 / (2 sum w^2)) = 10.1 (the audit's exact sandwich: 9.7-9.8
    for a broad line). Summed to its first zero, the residual f of 2000-point
    stretches of noise made by the processing model has a median within
    0.8-1.1 of it; over 10 lags it read 0.45 (capped at sqrt(21) = 4.58;
    audit20 08#4)."""
    n, si, sw, lb = 4096, 16384, 50000.0, 100.0
    rng = np.random.default_rng(11)
    w = np.exp(-np.pi * lb * np.arange(n) / sw)
    f_exact = np.sqrt(si * w[0] ** 2 / (2 * np.sum(w * w)))
    fs = []
    for _ in range(20):
        y = _processed_noise(rng, n, si, w)
        s0 = int(rng.integers(0, si - 2000))
        rc = nc.residual_correlation(y[s0:s0 + 2000])
        assert not rc.cut
        fs.append(rc.f)
    assert 0.8 < np.median(fs) / f_exact < 1.1


def test_a_residual_still_correlated_at_the_limit_is_flagged():
    """A residual that is all slow misfit (a ramp) stays positively
    correlated past a quarter of its points: the sum stops there and says
    so, and an explicit lag count still sums exactly that many lags."""
    x = np.linspace(-1.0, 1.0, 400) ** 3
    rc = nc.residual_correlation(x)
    assert rc.cut and rc.max_lag == 100
    assert rc.to_dict()["cut"] is True
    rc10 = nc.residual_correlation(x, max_lag=10)
    assert rc10.max_lag == 10 and not rc10.cut


def test_segments_pool_without_crossing_a_gap():
    """Two runs of AR(1) noise joined end to end: the pooled ACF of the two
    runs equals that of one long run; the joint across the gap is skipped."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=20_000)
    b = 100.0 + rng.normal(size=20_000)          # offset: a joint would add correlation
    joined = np.concatenate([a, b])
    idx = np.concatenate([np.arange(20_000), 30_000 + np.arange(20_000)])
    segs = nc.segments_of(idx)
    assert [s.size for s in segs] == [20_000, 20_000]
    rc = nc.residual_correlation(joined, segs)
    assert abs(rc.lag1) < 0.02
    assert nc.residual_correlation(joined).lag1 > 0.9    # the gap read as one trace


# --------------------------------------------------- prediction from processing
def test_rectangular_window_has_the_dirichlet_zeros():
    """No window, n points zero-filled to SI = 4n: rho(k) = Re sum_j
    e^{-2 pi i k j/SI} / n vanishes at every multiple of SI/n = 4."""
    pn = nc.predict(td=512, si=1024, sw_hz=1e4, wdw="none")
    rho = pn.acf(16)
    assert pn.n_complex == 256
    np.testing.assert_allclose(rho[[4, 8, 12, 16]], 0.0, atol=1e-12)
    k = np.arange(1, 4)
    j = np.arange(256)
    expect = np.cos(2 * np.pi * k[:, None] * j / 1024).sum(1) / 256
    np.testing.assert_allclose(rho[1:4], expect, rtol=1e-12)


def _rho_cosine_sum(w, si):
    """rho(k) = sum_j w_j^2 cos(2 pi j k / SI) / sum_j w_j^2 by a direct
    cosine sum, not an FFT (independent of noisecorr.acf_period)."""
    w2 = np.asarray(w, float) ** 2
    k = np.arange(si)[:, None]
    return np.cos(2 * np.pi * k * np.arange(w2.size) / si) @ w2 / w2.sum()


def _sandwich_inflation(rho, si, idx, J):
    """sqrt(diag[(J'J)^-1 J'RJ (J'J)^-1] / diag[(J'J)^-1]) and the
    sandwich diagonal itself, R_ab = rho(|i_a - i_b|)."""
    R = rho[np.abs(idx[:, None] - idx[None, :]) % si]
    A = np.linalg.inv(J.T @ J)
    S = np.diag(A @ J.T @ R @ J @ A)
    return np.sqrt(S / np.diag(A)), S


def _broad_gaussian_jacobian(idx, c, s):
    x = idx.astype(float)
    g = np.exp(-0.5 * ((x - c) / s) ** 2)
    return np.column_stack([g, g * (x - c) / s ** 2, g * (x - c) ** 2 / s ** 3])


def test_a_step_on_the_dirichlet_zeros_leaves_independent_points():
    """No window, SI = 4n: rho vanishes at every multiple of 4 (above), so
    the points of a fit of every 4th point are independent and f = 1
    exactly; the real spectrum holds 2n independent values (f(2) = 1 too),
    so step 4 keeps half of them: errors x sqrt(2) over step 1 or 2. The
    floor of every lag, subtracted at those zeros, gave f(4) = 0.71
    (audit20 08#3)."""
    pn = nc.predict(td=512, si=1024, sw_hz=1e4, wdw="none")
    assert pn.inflation(4) == pytest.approx(1.0, abs=1e-9)
    assert pn.inflation(8) == pytest.approx(1.0, abs=1e-9)
    assert pn.inflation(2) == pytest.approx(1.0, abs=0.01)
    assert pn.precision_cost(2) == pytest.approx(1.0, abs=0.01)
    assert pn.precision_cost(4) == pytest.approx(np.sqrt(2.0), abs=0.01)
    assert pn.suggested_step == 2


@pytest.mark.parametrize("wdw, lb, n, sw, zf, fwhm_hz", [
    ("none", 0.0, 600, 40000.0, 4, 2500.0),
    ("EM", 20.0, 600, 40000.0, 8, 2500.0),
    ("EM", 100.0, 400, 2048 * 24.4, 5, 5000.0)])
def test_inflation_and_cost_at_every_step_match_the_sandwich(wdw, lb, n, sw, zf, fwhm_hz):
    """A broad Gaussian (FWHM 2500-5000 Hz, fitted over +-6 FWHM: the cases
    of audit20/08-uncertainties/verify/v04_noise_sandwich.py) on every k-th
    spectrum point, k = 1 to 2 SI/n: the inflation and the precision cost
    (sandwich variance at k over that at 1) from the exact sandwich, with
    the ACF summed directly, equal f(k) and precision_cost(k) within 3 %.
    Before audit20 08#3 the floor of every lag made f(SI/n) 0.71 instead of
    1 without a window and 1.05 instead of 1.13 with EM 20 Hz x8; the
    suggested step is the largest whose sandwich cost stays within 2 %.
    (Lines a few correlation lengths wide are the separate case of 08#6.)"""
    si = n * zf
    t = np.arange(n) / sw
    w = np.ones(n) if wdw == "none" else np.exp(-np.pi * lb * t)
    rho = _rho_cosine_sum(w, si)
    pn = nc.predict(td=2 * n, si=si, sw_hz=sw, wdw=wdw, lb_hz=lb)
    hz_per_point = sw / si
    c, s = si / 2.0, fwhm_hz / (2 * np.sqrt(2 * np.log(2))) / hz_per_point
    sel = np.flatnonzero(np.abs(np.arange(si) - c) * hz_per_point <= 6 * fwhm_hz)
    base = None
    for k in range(1, 2 * zf + 1):
        idx = sel[::k]
        true, S = _sandwich_inflation(rho, si, idx, _broad_gaussian_jacobian(idx, c, s))
        if base is None:
            base = S
        np.testing.assert_allclose(true, pn.inflation(k), rtol=0.03)
        np.testing.assert_allclose(np.sqrt(S / base), pn.precision_cost(k), rtol=0.03)
    ks = pn.suggested_step
    idx = sel[::ks]
    _true, S = _sandwich_inflation(rho, si, idx, _broad_gaussian_jacobian(idx, c, s))
    assert np.all(np.sqrt(S / base) <= 1.02)


def test_exponential_window_matches_the_geometric_sum():
    """EM: w_j^2 = q^j with q = exp(-2 pi LB / SW), so
    sum_j q^j e^{-i t j} = (1 - (q e^{-it})^n) / (1 - q e^{-it})."""
    td, tdeff, si, sw, lb = 2048, 800, 2048, 1e5, 100.0
    pn = nc.predict(td=td, tdeff=tdeff, si=si, sw_hz=sw, wdw="EM", lb_hz=lb)
    n = tdeff // 2
    q = np.exp(-2 * np.pi * lb / sw)
    k = np.arange(0, 11)
    z = q * np.exp(-2j * np.pi * k / si)
    expect = np.real((1 - z ** n) / (1 - z)) / ((1 - q ** n) / (1 - q))
    np.testing.assert_allclose(pn.acf(10), expect, rtol=1e-9, atol=1e-12)
    # the constant part: half the first point's share, 1/2 w0^2 / sum w^2
    assert pn.floor() == pytest.approx(0.5 / ((1 - q ** n) / (1 - q)), rel=0.05)
    # and the local inflation's closed form for an exponential window
    assert pn.inflation() == pytest.approx(np.sqrt(si * 0.5 * (1 - q) / (1 - q ** n)), rel=0.01)


@pytest.mark.parametrize("wdw,lb,ssb", [("EM", 100.0, 0.0), ("none", 0.0, 0.0),
                                        ("QSINE", 0.0, 2.0)])
def test_prediction_matches_noise_made_by_the_processing_model(wdw, lb, ssb):
    """Noise generated here (not by noisecorr) through the processing model:
    its sample ACF at lags 1, 2, 3, 5, 10 and its decimated ACF agree with
    the prediction."""
    pn = nc.predict(td=2048, tdeff=800, si=2048, sw_hz=1e5, wdw=wdw, lb_hz=lb, ssb=ssb)
    rng = np.random.default_rng(7)
    e = np.array([_processed_noise(rng, pn.n_complex, pn.si, pn.weights) for _ in range(300)])
    meas = [np.mean(np.sum(e[:, :-k] * e[:, k:], 1) / np.sum(e * e, 1)) for k in (1, 2, 3, 5, 10)]
    np.testing.assert_allclose(meas, pn.acf(10)[[1, 2, 3, 5, 10]], atol=0.02)
    d = e[:, ::5]
    meas5 = np.mean(np.sum(d[:, :-1] * d[:, 1:], 1) / np.sum(d * d, 1))
    assert meas5 == pytest.approx(pn.lag1(step=5), abs=0.02)


def test_inflation_matches_the_least_squares_sandwich():
    """A broad Gaussian line (amplitude, position, width) on processed
    noise: the exact sandwich sqrt(diag[(J'J)^-1 J'RJ (J'J)^-1] / diag[(J'J)^-1])
    with R the Toeplitz matrix of the predicted ACF equals the local
    inflation within a few % (the smooth-Jacobian limit), all points and
    every 5th point."""
    pn = nc.predict(td=2048, tdeff=800, si=2048, sw_hz=1e5, wdw="EM", lb_hz=100.0)
    rho = pn.acf_period()
    x = np.arange(2048, dtype=float)
    c, s = 1000.0, 60.0                         # 60 points: far wider than the lobe
    g = np.exp(-0.5 * ((x - c) / s) ** 2)
    J = np.column_stack([g, g * (x - c) / s ** 2, g * (x - c) ** 2 / s ** 3])
    for step in (1, 5):
        Jd = J[::step]
        idx = np.arange(Jd.shape[0]) * step
        R = rho[np.abs(idx[:, None] - idx[None, :]) % pn.si]
        A = np.linalg.inv(Jd.T @ Jd)
        ratio = np.sqrt(np.diag(A @ Jd.T @ R @ Jd @ A) / np.diag(A))
        np.testing.assert_allclose(ratio, pn.inflation(step), rtol=0.05)


def test_shipped_27al_example_is_predicted_and_matches_its_baseline():
    """The 27Al example's own procs (TD 2048, TDeff 800, SI 2048, EM 100 Hz):
    400 complex points, zero fill x5.12, k = 5. The prediction's lag-1 and
    lag-3 values agree with the signal-free baseline of the spectrum itself
    (quietest 128-point windows outside 150 ... -80 ppm, each detrended by a
    quadratic; the coverage study measured 0.889 / 0.339 this way)."""
    if not AL27.exists():
        pytest.skip("shipped example not present")
    from larmor import loader

    pn = nc.predict_for_expno(AL27)
    assert (pn.td, pn.tdeff, pn.si, pn.n_complex, pn.wdw) == (2048, 800, 2048, 400, "EM")
    assert pn.zero_fill == pytest.approx(5.12) and pn.suggested_step == 5
    x, y, _rec, _m, _w = loader.load_any(str(AL27))
    x, y = np.asarray(x, float), np.asarray(y, float)
    width, cands = 128, []
    for s0 in range(0, y.size - width, width // 2):
        xs, ys = x[s0:s0 + width], y[s0:s0 + width]
        if xs.max() >= -80.0 and xs.min() <= 150.0:
            continue
        t = (xs - xs.mean()) / np.ptp(xs)
        r = ys - np.polyval(np.polyfit(t, ys, 2), t)
        cands.append((float(np.std(r)), s0, r))
    cands.sort(key=lambda c: c[0])
    keep, used = [], []
    for sd, s0, r in cands:
        if sd > 1.3 * cands[0][0] or len(keep) >= 8:
            break
        if any(abs(s0 - u) < width for u in used):
            continue
        keep.append(r)
        used.append(s0)
    rho = nc.acf(keep, 3)
    assert rho[1] == pytest.approx(pn.acf(3)[1], abs=0.02)
    assert rho[3] == pytest.approx(pn.acf(3)[3], abs=0.03)


def test_recipe_prediction_refuses_what_it_cannot_know():
    base = {"source_kind": "bruker", "source_path": str(AL27), "processing": [],
            "larmor_frequency_MHz": 130.3175616}
    if AL27.exists():
        pn, why = nc.predict_for_recipe(base)
        assert pn is not None and why == ""
        # a LARMOR window on top of TopSpin's changes the correlation
        pn, why = nc.predict_for_recipe(dict(base, processing=[{"op": "em", "lb_hz": 50}]))
        assert pn is None and "em" in why
        # an axis whose spacing is not SW/SI of the processing
        pn, why = nc.predict_for_recipe(base, exp_ppm=np.linspace(0, 100, 50))
        assert pn is None and "spacing" in why
    pn, why = nc.predict_for_recipe(dict(base, processing_from_raw=True))
    assert pn is None and "raw FID" in why
    pn, why = nc.predict_for_recipe({"source_kind": "csv", "source_path": "x.csv"})
    assert pn is None and why
    with pytest.raises(ValueError):
        nc.predict(td=2048, si=2048, sw_hz=1e5, wdw=5)      # TRAP: not reproduced


# ---------------------------------------------------------------- synthesis
def test_correlated_noise_has_the_requested_acf_and_std():
    rng = np.random.default_rng(11)
    # one period of the processing ACF: the draw is the processing model
    pn = nc.predict(td=2048, tdeff=800, si=2048, sw_hz=1e5, wdw="EM", lb_hz=100.0)
    e = np.array([nc.correlated_noise(rng, 2048, 3.0, pn.acf_period(), period=True)
                  for _ in range(300)])
    assert e.std() == pytest.approx(3.0, rel=0.02)
    meas = [np.mean(np.sum(e[:, :-k] * e[:, k:], 1) / np.sum(e * e, 1)) for k in (1, 2, 3, 5)]
    np.testing.assert_allclose(meas, pn.acf(5)[[1, 2, 3, 5]], atol=0.02)
    # a truncated ACF (AR(1) up to lag 30) embedded on a circle
    phi = 0.7
    e = np.array([nc.correlated_noise(rng, 1000, 1.0, phi ** np.arange(31)) for _ in range(300)])
    assert e.std() == pytest.approx(1.0, rel=0.02)
    meas = [np.mean(np.sum(e[:, :-k] * e[:, k:], 1) / np.sum(e * e, 1)) for k in (1, 2, 4)]
    np.testing.assert_allclose(meas, phi ** np.array([1, 2, 4]), atol=0.02)
