"""dmfit interchange checked against dmfit's own output (audit20 15#1, 15#2,
15#3, 15#6, 15#9, 10#11).

The two parameter blocks below are copied verbatim from fits that dmfit
20230120 made itself on the 27Al and 11B example spectra shipped in
examples/ (paper/measurements/dmfit_runs/al27_example.fxmla and
b11_example.fxmla, RUN_LOG.md), and the populations are the '% computed'
of dmfit's own report on those fits. A correct import gives dmfit's
populations without a refit; until 0.17 the import gave 21.3 / 74.9 / 3.8 %
and 44.4 / 19.6 / 35.9 %."""
import numpy as np
import pytest

from larmor import engine, quantify
from larmor.io import export, fxmla
from larmor.recipe import Param, Recipe, SiteModel

AL27 = """<?xml version="1.0" encoding="utf-8" ?>
<NMRFit>
<FitParameters>
	<DMFitVersion>20230120</DMFitVersion>
	<FitMode>0</FitMode>
	<FitModeAsc>Fit 1D</FitModeAsc>
	<Dimension>F2
		<nucleus>27Al</nucleus>
		<frequency>130.3175616</frequency>
		<spinrate>26</spinrate>
		<line>
			<ModelName>CzSimple</ModelName>
			<Name>AlO$_4$</Name>
			<amp Fit="*"  Error="3.37607">1744.010156</amp>
			<pos Fit="*"  Unit="ppm" Error="0.01055">63.58076197</pos>
			<gl>0.5</gl>
			<dCS Fit="*"  Unit="ppm" Error="0.07165">15.45435344</dCS>
			<CQ Fit="*"  Error="0.44539">6466.128552</CQ>
			<d>5</d>
			<sCZ_CQ>3233.064276</sCZ_CQ>
			<CQ_max>6466.128552</CQ_max>
		</line>
		<line>
			<ModelName>CzSimple</ModelName>
			<Name>AlO$_5$</Name>
			<amp Fit="*"  Error="53.26564">6774.853851</amp>
			<pos Fit="*"  Unit="ppm" Error="0.00087">23.74229397</pos>
			<gl>0.5</gl>
			<dCS Fit="*"  Unit="ppm" Error="0.22768">27.56392881</dCS>
			<CQ Fit="*"  Error="0.09520">1662.967104</CQ>
			<d>5</d>
			<sCZ_CQ>831.4835518</sCZ_CQ>
			<CQ_max>1662.967104</CQ_max>
		</line>
		<line>
			<ModelName>CzSimple</ModelName>
			<Name>AlO$_6$</Name>
			<amp Fit="*"  Error="2.95333">332.347259</amp>
			<pos Fit="*"  Unit="ppm" Error="0.04038">5.714280986</pos>
			<gl>0.5</gl>
			<dCS Fit="*"  Unit="ppm" Error="0.34546">14.10018276</dCS>
			<CQ Fit="*"  Error="1.87258">6303.634972</CQ>
			<d>5</d>
			<sCZ_CQ>3151.817486</sCZ_CQ>
			<CQ_max>6303.634972</CQ_max>
		</line>
	</Dimension>
</FitParameters>
</NMRFit>
"""
AL27_DMFIT_PCT = (69.56, 17.87, 12.57)

B11 = """<?xml version="1.0" encoding="utf-8" ?>
<NMRFit>
<FitParameters>
	<DMFitVersion>20230120</DMFitVersion>
	<FitMode>0</FitMode>
	<FitModeAsc>Fit 1D</FitModeAsc>
	<Dimension>F2
		<nucleus>11B</nucleus>
		<frequency>160.4606</frequency>
		<spinrate>20000</spinrate>
		<line>
			<ModelName>Amorphous</ModelName>
			<amp Fit="*"  Error="63.81671">926.975433</amp>
			<pos Fit="*"  Unit="ppm" Error="0.88399">16.3698</pos>
			<gl>0</gl>
			<dCS Fit="*"  Unit="ppm" Error="1.22509">5.286599997</dCS>
			<em_au>-200</em_au>
			<lb  Unit="ppm">-1.112950572</lb>
			<CQ Fit="*"  Error="38.89467">2099.19</CQ>
			<etaQ Fit="*"  Error="2.92377">0.07350000512</etaQ>
			<FWHM_CQ Fit="*"  Error="319.50973">196.3399989</FWHM_CQ>
			<FWHM_etaQ Fit="*"  Error="2335979553.09095">0.8171691048</FWHM_etaQ>
		</line>
		<line>
			<ModelName>Amorphous</ModelName>
			<amp Fit="*"  Error="27.42653">409.0530189</amp>
			<pos Fit="*"  Unit="ppm" Error="0.56218">11.4201</pos>
			<gl>0</gl>
			<dCS Fit="*"  Unit="ppm" Error="1.48635">3.437400012</dCS>
			<em_au>-200</em_au>
			<lb  Unit="ppm">-1.341330885</lb>
			<CQ Fit="*"  Error="24.20348">2561.14</CQ>
			<etaQ Fit="*"  Error="0.37595">0.1969999969</etaQ>
			<FWHM_CQ Fit="*"  Error="447.02984">44.46999184</FWHM_CQ>
			<FWHM_etaQ Fit="*"  Error="3117753456.06991">-0.9529</FWHM_etaQ>
		</line>
		<line>
			<ModelName>Gaus/Lor</ModelName>
			<amp Fit="*"  Error="8.78273">870.3136912</amp>
			<pos Fit="*"  Unit="ppm" Error="0.01078">-0.3068000001</pos>
			<wid Fit="*"  Unit="ppm" Error="0.01620">2.8744</wid>
			<gl>1</gl>
			<T2>0.6901355136</T2>
		</line>
	</Dimension>
</FitParameters>
</NMRFit>
"""
B11_DMFIT_PCT = (35.41, 23.26, 41.33)


def _imported(tmp_path, text, name):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return fxmla.to_recipe(fxmla.read(p))


@pytest.mark.parametrize("text, ref", [(AL27, AL27_DMFIT_PCT), (B11, B11_DMFIT_PCT)],
                         ids=["27Al CzSimple", "11B Amorphous"])
def test_imported_dmfit_fit_gives_dmfit_populations(tmp_path, text, ref):
    """dmfit's CzSimple and Amorphous <amp> set the line's area through the
    second-order breadth, C amp f(I) (CQ/nu0)^2 1e6 (measured on dmfit's own
    line export, paper/measurements/audit20/fix/m3/m3_amp_law.log); the
    imported lines must carry dmfit's populations. Measured: within 0.04
    points here and 0.09 over seven dmfit fits (m3_import_check.log)."""
    recipe, _ = _imported(tmp_path, text, "fit.fxmla")
    got = [r["fraction_pct"] for r in quantify.quantify(recipe)["rows"]]
    assert got == pytest.approx(ref, abs=0.15)


def test_export_writes_the_layout_dmfit_writes(tmp_path):
    """dmfit 20230120 read LARMOR's nested <GaussLor>/<QUAD> layout with CQ
    x 1.0583, ignored the SIMP block's X0 (spectrum 41 ppm off) and took a
    spin rate of 26 for 26 Hz. The export now follows dmfit's own file: the
    parameters of a CzSimple line flat and in dmfit's order, CQ without a
    unit, the spin rate in Hz, the spectrum as CSDM JSON whose first
    coordinate is the first point's frequency."""
    import json
    import re
    import xml.etree.ElementTree as ET

    recipe, _ = _imported(tmp_path, AL27, "fit.fxmla")
    recipe.spin_rate_Hz = 26000.0
    ppm = np.linspace(425.1385, -341.8431, 2048)
    amp = np.exp(-((ppm - 60.0) / 20.0) ** 2) * 400.0
    text = export.export_fxmla(recipe, ppm, amp, tmp_path / "out.fxmla")

    root = ET.fromstring(text)
    dim = root.find("FitParameters/Dimension")
    assert float(dim.findtext("spinrate")) == 26000.0
    line = dim.findall("line")[0]
    # dmfit's own save of a CzSimple line (al27_example.fxmla above)
    assert [el.tag for el in line] == ["ModelName", "Name", "amp", "pos", "gl", "dCS",
                                       "CQ", "d", "sCZ_CQ", "CQ_max"]
    assert line.find("CQ").get("Unit") is None
    assert float(line.findtext("CQ")) == pytest.approx(2 * float(line.findtext("sCZ_CQ")))
    data = json.loads(root.findtext("ExpData/Data"))["csdm"]["dimensions"][0]
    first_hz = float(re.match(r"\S+", data["coordinates_offset"]).group(0))
    assert first_hz == pytest.approx(425.1385 * 130.3175616, rel=1e-10)

    # LARMOR reads its own export back: same axis, same intensities (float32)
    dm = fxmla.read(tmp_path / "out.fxmla")
    assert dm.spectrum.ppm == pytest.approx(ppm, abs=1e-8)
    assert dm.spectrum.amplitude == pytest.approx(amp, rel=1e-6, abs=1e-5)


def test_round_trip_keeps_czjzek_and_amorphous_amplitudes(tmp_path):
    """Export then import: the amplitude of every CzSimple / Amorphous line
    comes back (the same area law both ways), and the spin rate too. The
    11B lines carry a line broadening, which dmfit derives from em_au and
    LARMOR does not write (fxmla_losses), so it is set to 0 first: a lost
    broadening keeps the area and changes the peak."""
    al, _ = _imported(tmp_path, AL27, "a.fxmla")
    b, _ = _imported(tmp_path, B11, "b.fxmla")
    b.sites[0].params["line_fwhm_ppm"].value = 0.7
    assert any("line_fwhm" in x for x in export.fxmla_losses(b))
    for s in b.sites:
        if "line_fwhm_ppm" in s.params:
            s.params["line_fwhm_ppm"].value = 0.0
    assert export.fxmla_losses(b) == []
    for r, nm in ((al, "a"), (b, "b")):
        ppm = np.linspace(200.0, -100.0, 1500)
        export.export_fxmla(r, ppm, np.zeros_like(ppm), tmp_path / f"{nm}_out.fxmla")
        back, _ = fxmla.to_recipe(fxmla.read(tmp_path / f"{nm}_out.fxmla"))
        assert back.spin_rate_Hz == pytest.approx(r.spin_rate_Hz)
        for s1, s2 in zip(r.sites, back.sites):
            assert s2.model == s1.model
            assert s2.params["amplitude"].value == pytest.approx(
                s1.params["amplitude"].value, rel=1e-6), s1.label


def test_a_gl_norm_line_is_exported_as_the_same_curve(tmp_path):
    """gl_norm's amplitude is an area and gl an area fraction; dmfit's
    Gaus/Lor has a height and a height fraction. The re-imported Gaus/Lor
    must draw the curve gl_norm drew (it was 5.7 times the area before)."""
    site = SiteModel(model="gl_norm", label="g", params={
        "isotropic_chemical_shift_ppm": Param(3.0), "shift_fwhm_ppm": Param(4.0),
        "gl": Param(0.3), "amplitude": Param(100.0)})
    r = Recipe(nucleus="1H", larmor_frequency_MHz=400.0, sites=[site])
    ppm = np.linspace(-40.0, 40.0, 4001)
    export.export_fxmla(r, ppm, np.zeros_like(ppm), tmp_path / "g.fxmla")
    back, _ = fxmla.to_recipe(fxmla.read(tmp_path / "g.fxmla"))
    assert back.sites[0].model == "gauss_lor"
    _, y1, _ = engine.simulate(r, exp_ppm=ppm)
    _, y2, _ = engine.simulate(back, exp_ppm=ppm)
    assert np.max(np.abs(y2 - y1)) < 1e-6 * np.max(y1)
    assert export.fxmla_losses(r) == []


def test_models_without_a_dmfit_line_are_listed_and_not_rescaled(tmp_path):
    """ext_czjzek has no dmfit line: it goes out as a Gaus/Lor envelope with
    its own amplitude (it was multiplied by the old CzSimple ratio 3.92),
    and fxmla_losses names it; a broadened Czjzek line names its lost
    line_fwhm. Amplitudes keep their digits (1.2e-5 was written 0.000012)."""
    sites = [SiteModel(model="ext_czjzek", label="e", params={
                 "isotropic_chemical_shift_ppm": Param(60.0), "Cq_MHz": Param(5.0),
                 "eta": Param(0.2), "eps": Param(0.3), "shift_fwhm_ppm": Param(5.0),
                 "line_fwhm_ppm": Param(0.0), "amplitude": Param(1.2345678e-05)}),
             SiteModel(model="czjzek", label="c", params={
                 "isotropic_chemical_shift_ppm": Param(10.0), "sigma_Cq_MHz": Param(1.0),
                 "shift_fwhm_ppm": Param(5.0), "line_fwhm_ppm": Param(4.0),
                 "amplitude": Param(1.0)})]
    r = Recipe(nucleus="27Al", larmor_frequency_MHz=130.3, spin_rate_Hz=20000.0, sites=sites)
    ppm = np.linspace(150.0, -100.0, 800)
    text = export.export_fxmla(r, ppm, np.zeros_like(ppm), tmp_path / "e.fxmla")
    lost = export.fxmla_losses(r)
    assert any(x.startswith("e:") and "Gaus/Lor" in x for x in lost)
    assert any(x.startswith("c:") and "line_fwhm" in x for x in lost)
    back, _ = fxmla.to_recipe(fxmla.read(tmp_path / "e.fxmla"))
    assert back.sites[0].params["amplitude"].value == pytest.approx(1.2345678e-05, rel=1e-8)
    assert "exported as Gaus/Lor" in text


def test_files_dmfit_writes_open(tmp_path):
    """dmfit 20230120 leaves out parameters whose value is 0 (a line at
    0 ppm has no <pos>); a negative amplitude is reported, not silently
    flipped; an Amorphous CQ above LARMOR's range is reported."""
    text = AL27.replace(
        '<pos Fit="*"  Unit="ppm" Error="0.04038">5.714280986</pos>', "")
    text = text.replace(">332.347259</amp>", ">-332.347259</amp>")
    recipe, warnings = _imported(tmp_path, text, "z.fxmla")
    assert recipe.sites[2].params["isotropic_chemical_shift_ppm"].value == 0.0
    assert any("negative" in w for w in warnings)

    big = B11.replace(">2099.19</CQ>", ">8500</CQ>")
    _, warnings = _imported(tmp_path, big, "big.fxmla")
    assert any("clamped" in w for w in warnings)
