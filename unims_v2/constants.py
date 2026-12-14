"""MassSpecGym v1.5 physical constants, element tables, and acquisition vocabularies."""

from __future__ import annotations

import os
from typing import Dict, Tuple

# Official MassSpecGym v1.5 spectral grid constants
MZ_MAX: float = 1005.0
BIN_SIZE: float = 0.01
N_BINS: int = 100500  # torch.arange(0.01, 1005.01, 0.01) -> 100,500 bins
SIM_REF_MZ_MIN: float = 10.0
SIM_REF_MZ_MAX: float = 1000.0
MAX_PEAKS: int = 128

# Exact monoisotopic masses (IUPAC / RDKit exact isotope masses)
PROTON_MASS: float = 1.007276466621
HYDROGEN_MASS: float = 1.00782503223
ELECTRON_MASS: float = 0.000548579909
SODIUM_ION_MASS: float = 22.989218  # Na+ = 22.98976928 - e-
POTASSIUM_ION_MASS: float = 38.963158
AMMONIUM_ION_MASS: float = 18.033823

ADDUCT_MASS_SHIFT: Dict[str, float] = {
    "[M+H]+": PROTON_MASS,
    "[M+Na]+": SODIUM_ION_MASS,
    "[M+K]+": POTASSIUM_ION_MASS,
    "[M+NH4]+": AMMONIUM_ION_MASS,
    "[M-H]-": -PROTON_MASS,
    "[M+Cl]-": 34.969402,
    "[M+H-H2O]+": PROTON_MASS - 18.010564684,
    "[M+2H]2+": 2.0 * PROTON_MASS,
}

ADDUCT_CHARGE: Dict[str, int] = {
    "[M+H]+": 1,
    "[M+Na]+": 1,
    "[M+K]+": 1,
    "[M+NH4]+": 1,
    "[M-H]-": -1,
    "[M+Cl]-": -1,
    "[M+H-H2O]+": 1,
    "[M+2H]2+": 2,
}

ADDUCTS: Tuple[str, ...] = (
    "[M+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H]-",
    "[M+Cl]-",
    "[M+H-H2O]+",
    "[M+2H]2+",
)
ADDUCT_TO_ID: Dict[str, int] = {a: i for i, a in enumerate(ADDUCTS)}
ADDUCT_UNK_ID: int = len(ADDUCTS)

INSTRUMENTS: Tuple[str, ...] = (
    "orbitrap",
    "qtof",
    "tof",
    "ft",
    "it",
    "other",
)
INSTRUMENT_TO_ID: Dict[str, int] = {k: i for i, k in enumerate(INSTRUMENTS)}
INSTRUMENT_UNK_ID: int = len(INSTRUMENTS)

# Compact chemical element vocabulary covering 100% of organic/metabolite/MassSpecGym elements
# (verified dynamically in Phase 0 against MassSpecGym1.5.tsv train/val; plus OTHER bucket).
ELEMENTS: Tuple[str, ...] = (
    "C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I",
    "B", "Si", "Se", "As", "Na", "K", "Ca", "Mg", "Fe", "Zn",
    "Cu", "Mn", "Co", "Ni", "Cr", "Mo", "Al", "Li", "Sn", "Bi",
    "Ge", "Te", "Sb", "Hg", "Pb", "Pt", "Pd", "Au", "Ag", "Gd",
    "Ga", "In", "Tl", "V", "Ti", "Zr", "W", "Re", "Ru", "Rh",
    "Os", "Ir", "Ba", "Sr", "Cs", "Rb", "Be", "Cd", "La", "Ce",
)
ELEMENT_TO_ID: Dict[str, int] = {e: i for i, e in enumerate(ELEMENTS)}
N_ELEMENTS: int = len(ELEMENTS)  # 60 elements; zero-count slots are masked out cleanly
FORMULA_MAX_COUNT: int = 256

# Exact monoisotopic masses for common elements (fallback to RDKit PeriodicTable if needed)
MONOISOTOPIC_MASS: Dict[str, float] = {
    "H": 1.00782503223,
    "B": 11.00930536,
    "C": 12.0000000,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "Na": 22.9897692820,
    "Mg": 23.985041697,
    "Al": 26.98153853,
    "Si": 27.97692653465,
    "P": 30.97376199842,
    "S": 31.9720711744,
    "Cl": 34.968852682,
    "K": 38.9637064864,
    "Ca": 39.962590863,
    "Fe": 55.93493633,
    "Cu": 62.92959772,
    "Zn": 63.92914201,
    "As": 74.92159457,
    "Se": 79.9165218,
    "Br": 78.9183376,
    "I": 126.9044719,
}

# Collision energy bins (0-120 eV in 2 eV bins + overflow + unknown)
CE_BIN_WIDTH: float = 2.0
CE_N_BINS: int = 61
CE_OVERFLOW_ID: int = CE_N_BINS
CE_UNK_ID: int = CE_N_BINS + 1
N_CE_BINS: int = CE_N_BINS + 2

# Default configurable paths (override via environment variables or CLI flags)
DEFAULT_DATA_ROOT: str = os.environ.get("UNIMS_DATA_ROOT", "./data")
DEFAULT_WORKSPACE: str = os.environ.get("UNIMS_WORKSPACE", ".")


def normalize_instrument(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().lower()
    if not s or s in ("nan", "none", "unknown", "null"):
        return None
    if "orbitrap" in s or "exactive" in s or "lumos" in s or "exploris" in s or "velos" in s:
        return "orbitrap"
    if "qtof" in s or "q-tof" in s or "q tof" in s or "impact" in s or "timstof" in s or "synapt" in s or "xevo" in s:
        return "qtof"
    if "ft" in s or "icr" in s:
        return "ft"
    if "tof" in s:
        return "tof"
    if "ion trap" in s or "it" == s or "ltq" in s or "lcq" in s:
        return "it"
    return "other"


def ce_to_bin(ce: float | None) -> int:
    if ce is None:
        return CE_UNK_ID
    try:
        v = float(ce)
    except (TypeError, ValueError):
        return CE_UNK_ID
    if not (v > 0.0) or v != v:  # NaN or <= 0 (GNPS uses 0 for missing)
        return CE_UNK_ID
    b = int(v // CE_BIN_WIDTH)
    if b >= CE_N_BINS:
        return CE_OVERFLOW_ID
    return b
