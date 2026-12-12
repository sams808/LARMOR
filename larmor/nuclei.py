"""Isotope database + periodic-table layout for the NMR table utility.

Spin and γ come from mrsimulator's ISOTOPE_DATA; quadrupole moments and
natural abundances from IUPAC 2001 (``Q_IUPAC_2001_FM2``,
``ABUNDANCE_IUPAC_2001``; mrsimulator's value only for an isotope IUPAC does
not list); this module adds element names and a standard periodic-table grid, and the Larmor-
frequency algebra (set B0 in T, or set your magnet's ¹H frequency and read every
nucleus).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

GAMMA_1H = 42.57747920984721        # MHz/T (mrsimulator)

#: Nuclear quadrupole moments Q in fm^2 (1 b = 100 fm^2), as printed in
#: Tables 2 and 3 of R. K. Harris et al., "NMR nomenclature. Nuclear spin
#: properties and conventions for chemical shifts (IUPAC Recommendations
#: 2001)", Pure Appl. Chem. 73, 1795 (2001) (values from Mills et al. and
#: Pyykko 2001; the paper warns some may be off by 20-30 %). Read from both
#: printings of the table (PAC 2001 and Magn. Reson. Chem. 40, 489 (2002));
#: paper/measurements/audit20/fix/m4/parse_q.py. mrsimulator's table differs
#: by up to 28 % (209Bi -0.37 b), audit20 03#4.
Q_IUPAC_2001_FM2 = {
    "2H": 0.2860, "6Li": -0.0808, "7Li": -4.01, "9Be": 5.288, "10B": 8.459,
    "11B": 4.059, "14N": 2.044, "17O": -2.558, "21Ne": 10.155, "23Na": 10.4,
    "25Mg": 19.94, "27Al": 14.66, "33S": -6.78, "35Cl": -8.165,
    "37Cl": -6.435, "39K": 5.85, "40K": -7.3, "41K": 7.11, "43Ca": -4.08,
    "45Sc": -22.0, "47Ti": 30.2, "49Ti": 24.7, "50V": 21.0, "51V": -5.2,
    "53Cr": -15.0, "55Mn": 33.0, "59Co": 42.0, "61Ni": 16.2, "63Cu": -22.0,
    "65Cu": -20.4, "67Zn": 15.0, "69Ga": 17.1, "71Ga": 10.7, "73Ge": -19.6,
    "75As": 31.4, "79Br": 31.3, "81Br": 26.2, "83Kr": 25.9, "85Rb": 27.6,
    "87Rb": 13.35, "87Sr": 33.5, "91Zr": -17.6, "93Nb": -32.0, "95Mo": -2.2,
    "97Mo": 25.5, "99Tc": -12.9, "99Ru": 7.9, "101Ru": 45.7, "105Pd": 66.0,
    "113In": 79.9, "115In": 81.0, "121Sb": -36.0, "123Sb": -49.0,
    "127I": -71.0, "131Xe": -11.4, "133Cs": -0.343, "135Ba": 16.0,
    "137Ba": 24.5, "138La": 45.0, "139La": 20.0, "177Hf": 336.5,
    "179Hf": 379.3, "181Ta": 317.0, "185Re": 218.0, "187Re": 207.0,
    "189Os": 85.6, "191Ir": 81.6, "193Ir": 75.1, "197Au": 54.7,
    "201Hg": 38.6, "209Bi": -51.6,
    # Table 3 (lanthanides and actinides)
    "141Pr": -5.89, "143Nd": -63.0, "145Nd": -33.0, "147Sm": -25.9,
    "149Sm": 7.4, "151Eu": 90.3, "153Eu": 241.2, "155Gd": 127.0,
    "157Gd": 135.0, "159Tb": 143.2, "161Dy": 250.7, "163Dy": 264.8,
    "165Ho": 358.0, "167Er": 356.5, "173Yb": 280.0, "175Lu": 349.0,
    "176Lu": 497.0, "235U": 493.6,
}

#: Natural abundance x/% where IUPAC 2001 (Harris et al., Pure Appl. Chem.
#: 73, 1795 (2001), Tables 1-3, the "x/%" column) differs from mrsimulator's
#: table; the other 93 isotopes both printings give agree with
#: mrsimulator (paper/measurements/audit20/fix/m4/parse_abund.py and .log,
#: audit20 03#10). 2H 0.015 -> 0.0115 moved its receptivity by 30 %, 13C
#: 1.11 -> 1.07 by 3.9 %.
ABUNDANCE_IUPAC_2001 = {
    "1H": 99.9885, "2H": 0.0115, "10B": 19.9, "11B": 80.1, "13C": 1.07,
    "14N": 99.632, "15N": 0.368, "29Si": 4.6832, "33S": 0.76, "35Cl": 75.78,
    "37Cl": 24.22, "61Ni": 1.1399, "73Ge": 7.73, "129Xe": 26.44,
    "131Xe": 21.18, "167Er": 22.93, "187Os": 1.96, "189Os": 16.15,
    "235U": 0.72,
}


def quadrupole_moment_barn(symbol: str) -> float:
    """Q (barn) of an isotope: IUPAC 2001 (``Q_IUPAC_2001_FM2``), or
    mrsimulator's value for an isotope the IUPAC tables do not list (0 for
    spin 1/2)."""
    if symbol in Q_IUPAC_2001_FM2:
        return Q_IUPAC_2001_FM2[symbol] / 100.0
    from mrsimulator.spin_system.isotope import ISOTOPE_DATA

    return float(ISOTOPE_DATA[symbol]["quadrupole_moment"])

_ELEMENTS = [
    (1, "H", "Hydrogen"), (2, "He", "Helium"), (3, "Li", "Lithium"),
    (4, "Be", "Beryllium"), (5, "B", "Boron"), (6, "C", "Carbon"),
    (7, "N", "Nitrogen"), (8, "O", "Oxygen"), (9, "F", "Fluorine"),
    (10, "Ne", "Neon"), (11, "Na", "Sodium"), (12, "Mg", "Magnesium"),
    (13, "Al", "Aluminium"), (14, "Si", "Silicon"), (15, "P", "Phosphorus"),
    (16, "S", "Sulfur"), (17, "Cl", "Chlorine"), (18, "Ar", "Argon"),
    (19, "K", "Potassium"), (20, "Ca", "Calcium"), (21, "Sc", "Scandium"),
    (22, "Ti", "Titanium"), (23, "V", "Vanadium"), (24, "Cr", "Chromium"),
    (25, "Mn", "Manganese"), (26, "Fe", "Iron"), (27, "Co", "Cobalt"),
    (28, "Ni", "Nickel"), (29, "Cu", "Copper"), (30, "Zn", "Zinc"),
    (31, "Ga", "Gallium"), (32, "Ge", "Germanium"), (33, "As", "Arsenic"),
    (34, "Se", "Selenium"), (35, "Br", "Bromine"), (36, "Kr", "Krypton"),
    (37, "Rb", "Rubidium"), (38, "Sr", "Strontium"), (39, "Y", "Yttrium"),
    (40, "Zr", "Zirconium"), (41, "Nb", "Niobium"), (42, "Mo", "Molybdenum"),
    (43, "Tc", "Technetium"), (44, "Ru", "Ruthenium"), (45, "Rh", "Rhodium"),
    (46, "Pd", "Palladium"), (47, "Ag", "Silver"), (48, "Cd", "Cadmium"),
    (49, "In", "Indium"), (50, "Sn", "Tin"), (51, "Sb", "Antimony"),
    (52, "Te", "Tellurium"), (53, "I", "Iodine"), (54, "Xe", "Xenon"),
    (55, "Cs", "Caesium"), (56, "Ba", "Barium"), (57, "La", "Lanthanum"),
    (58, "Ce", "Cerium"), (59, "Pr", "Praseodymium"), (60, "Nd", "Neodymium"),
    (61, "Pm", "Promethium"), (62, "Sm", "Samarium"), (63, "Eu", "Europium"),
    (64, "Gd", "Gadolinium"), (65, "Tb", "Terbium"), (66, "Dy", "Dysprosium"),
    (67, "Ho", "Holmium"), (68, "Er", "Erbium"), (69, "Tm", "Thulium"),
    (70, "Yb", "Ytterbium"), (71, "Lu", "Lutetium"), (72, "Hf", "Hafnium"),
    (73, "Ta", "Tantalum"), (74, "W", "Tungsten"), (75, "Re", "Rhenium"),
    (76, "Os", "Osmium"), (77, "Ir", "Iridium"), (78, "Pt", "Platinum"),
    (79, "Au", "Gold"), (80, "Hg", "Mercury"), (81, "Tl", "Thallium"),
    (82, "Pb", "Lead"), (83, "Bi", "Bismuth"), (84, "Po", "Polonium"),
    (85, "At", "Astatine"), (86, "Rn", "Radon"), (87, "Fr", "Francium"),
    (88, "Ra", "Radium"), (89, "Ac", "Actinium"), (90, "Th", "Thorium"),
    (91, "Pa", "Protactinium"), (92, "U", "Uranium"), (93, "Np", "Neptunium"),
    (94, "Pu", "Plutonium"), (95, "Am", "Americium"), (96, "Cm", "Curium"),
]
ELEMENT_NAME = {sym: name for _, sym, name in _ELEMENTS}
SYMBOL_OF_Z = {z: sym for z, sym, _ in _ELEMENTS}

#: standard periodic-table grid (row-major), None = gap; f-block on rows 8-9
PERIODIC_ROWS = [
    ["H", None, None, None, None, None, None, None, None, None, None, None,
     None, None, None, None, None, "He"],
    ["Li", "Be", None, None, None, None, None, None, None, None, None, None,
     "B", "C", "N", "O", "F", "Ne"],
    ["Na", "Mg", None, None, None, None, None, None, None, None, None, None,
     "Al", "Si", "P", "S", "Cl", "Ar"],
    ["K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
     "Ga", "Ge", "As", "Se", "Br", "Kr"],
    ["Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
     "In", "Sn", "Sb", "Te", "I", "Xe"],
    ["Cs", "Ba", "La", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
     "Tl", "Pb", "Bi", "Po", "At", "Rn"],
    ["Fr", "Ra", "Ac", None, None, None, None, None, None, None, None, None,
     None, None, None, None, None, None],
    [None, None, None, "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
     "Ho", "Er", "Tm", "Yb", "Lu", None],
    [None, None, None, "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", None, None,
     None, None, None, None, None, None],
]


#: How practical each element is for solid-state NMR of glasses -- the five
#: categories of Fig. 1 of R. E. Youngman, "NMR Spectroscopy in Glass
#: Science: A Review of the Elements", Materials 11, 476 (2018),
#: doi:10.3390/ma11040476 (open access), read cell by cell from the figure:
#: black = Favorable, grey = Challenging, dotted = Very Difficult, white =
#: Impractical, cross-hatched = "widely considered impossible for
#: solid-state NMR". The judgement is the author's, for oxide / chalcogenide
#: glasses at ordinary fields; a nucleus can be routine in a crystal and
#: still 'very difficult' in a glass (site distributions broaden it).
FEASIBILITY_SOURCE = ("R. E. Youngman, Materials 11, 476 (2018), Fig. 1 -- "
                      "doi:10.3390/ma11040476")
FEASIBILITY = {
    "favorable": (
        "H", "Li", "Be", "B", "C", "F", "Na", "Al", "Si", "P", "Sc", "V", "Pb"),
    "challenging": ("O", "Ga", "Se", "Y", "Mo", "Ag", "Sn", "Cs", "Tl"),
    "very_difficult": (
        "N", "Mg", "S", "K", "Ca", "Cu", "Ge", "As", "Rb", "Nb", "Sb", "Te",
        "La"),
    "impractical": (
        "He", "Ne", "Cl", "Ti", "Cr", "Mn", "Fe", "Co", "Ni", "Zn", "Br", "Kr",
        "Sr", "Zr", "Tc", "Ru", "Rh", "Pd", "Cd", "In", "I", "Xe", "Ba", "Hf",
        "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Bi", "Pr", "Nd", "Sm",
        "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "U", "Pu", "Am"),
    "impossible": (
        "Ar", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Ce", "Pm", "Th", "Pa", "Np",
        "Cm"),
}
#: label and one-line meaning of each category, in the figure's order
FEASIBILITY_LABEL = {
    "favorable": "Favorable",
    "challenging": "Challenging",
    "very_difficult": "Very difficult",
    "impractical": "Impractical",
    "impossible": "Impossible",
}
FEASIBILITY_NOTE = {
    "favorable": ("routine in glasses: a receptive spin-1/2 or a quadrupolar "
                  "nucleus whose lines stay tractable (e.g. 27Al, 11B, 23Na)"),
    "challenging": ("workable with effort: low receptivity or a sizeable "
                    "quadrupole moment -- enrichment (17O), long acquisitions "
                    "or high field (119Sn, 71Ga, 133Cs)"),
    "very_difficult": ("low gamma and/or a large quadrupole moment: very wide "
                       "lines, special sequences, often enrichment or the "
                       "highest fields (25Mg, 43Ca, 39K, 73Ge)"),
    "impractical": ("no isotope that gives a usable spectrum in a glass: "
                    "huge quadrupole moments, negligible receptivity or a "
                    "paramagnetic host"),
    "impossible": ("no stable NMR-active isotope for the solid state "
                   "(radioactive elements, argon)"),
}
_FEASIBILITY_OF = {el: cat for cat, els in FEASIBILITY.items() for el in els}


def feasibility(element: str) -> str | None:
    """The Youngman 2018 category of an element symbol ('favorable',
    'challenging', 'very_difficult', 'impractical', 'impossible'), or None
    for an element the figure does not show."""
    return _FEASIBILITY_OF.get(element)


@dataclass(frozen=True)
class Isotope:
    symbol: str                     # e.g. "27Al"
    element: str                    # "Al"
    mass: int                       # 27
    atomic_number: int
    spin: float                     # 2.5
    gamma_MHz_T: float              # signed, MHz/T
    quad_moment_barn: float
    abundance: float                # %

    @property
    def name(self) -> str:
        return ELEMENT_NAME.get(self.element, self.element)

    def larmor_MHz(self, B0_T: float) -> float:
        return abs(self.gamma_MHz_T) * B0_T

    def larmor_from_1H(self, h1_MHz: float) -> float:
        return abs(self.gamma_MHz_T) / GAMMA_1H * h1_MHz

    @property
    def receptivity_1H(self) -> float:
        """Receptivity relative to ¹H = (γ/γH)³ · abundance · I(I+1)/(0.75)."""
        rel = (abs(self.gamma_MHz_T) / GAMMA_1H) ** 3
        return rel * (self.abundance / 100.0) * (self.spin * (self.spin + 1.0) / 0.75)


def _split_symbol(sym: str) -> tuple[int, str]:
    i = 0
    while i < len(sym) and sym[i].isdigit():
        i += 1
    return int(sym[:i] or 0), sym[i:]


@lru_cache(maxsize=1)
def all_isotopes() -> list[Isotope]:
    from mrsimulator.spin_system.isotope import ISOTOPE_DATA

    out = []
    for sym, d in ISOTOPE_DATA.items():
        mass, el = _split_symbol(sym)
        if el not in ELEMENT_NAME:
            continue
        spin = (d["spin_multiplicity"] - 1) / 2.0
        out.append(Isotope(
            symbol=sym, element=el, mass=mass,
            atomic_number=int(d["atomic_number"]), spin=spin,
            gamma_MHz_T=float(d["gyromagnetic_ratio"]),
            quad_moment_barn=quadrupole_moment_barn(sym),
            abundance=float(ABUNDANCE_IUPAC_2001.get(sym, d["natural_abundance"]))))
    return out


@lru_cache(maxsize=1)
def isotopes_by_element() -> dict[str, list[Isotope]]:
    d: dict[str, list[Isotope]] = {}
    for iso in all_isotopes():
        if iso.spin > 0:                       # NMR-active only
            d.setdefault(iso.element, []).append(iso)
    for el in d:
        d[el].sort(key=lambda i: i.receptivity_1H, reverse=True)
    return d


def primary_isotope(element: str) -> Isotope | None:
    """Most receptive NMR-active isotope of an element (for the table cell)."""
    lst = isotopes_by_element().get(element)
    return lst[0] if lst else None


def b0_from_1H(h1_MHz: float) -> float:
    return h1_MHz / GAMMA_1H
