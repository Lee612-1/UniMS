"""Chemistry utilities: strict RDKit canonicalization, 14-char InChIKey, formulas, SAFE, and fingerprints."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from .constants import ELEMENT_TO_ID, ELEMENTS, FORMULA_MAX_COUNT, N_ELEMENTS

SLICER_CHAIN: Tuple[str, ...] = ("hr", "brics", "attach", "rotatable")
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def mol_from_smiles(smiles: str | None) -> Optional[Chem.Mol]:
    if not smiles or not isinstance(smiles, str):
        return None
    s = smiles.strip()
    if not s:
        return None
    try:
        mol = Chem.MolFromSmiles(s)
    except Exception:
        return None
    return mol


def canonical_smiles(smiles_or_mol: str | Chem.Mol | None, isomeric: bool = True) -> Optional[str]:
    mol = smiles_or_mol if isinstance(smiles_or_mol, Chem.Mol) else mol_from_smiles(smiles_or_mol)
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)
    except Exception:
        return None


@lru_cache(maxsize=2_000_000)
def _inchikey14_str(smiles: str) -> Optional[str]:
    mol = mol_from_smiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        ik = Chem.MolToInchiKey(mol)
    except Exception:
        return None
    if not ik or len(ik) < 14:
        return None
    key = ik[:14].strip()
    return key if len(key) == 14 else None


def inchikey14(smiles_or_mol: str | Chem.Mol | None) -> Optional[str]:
    """Strict 14-char connectivity InChIKey. Returns None on invalid/empty output."""
    if isinstance(smiles_or_mol, str):
        return _inchikey14_str(smiles_or_mol.strip())
    if smiles_or_mol is None or smiles_or_mol.GetNumAtoms() == 0:
        return None
    try:
        ik = Chem.MolToInchiKey(smiles_or_mol)
    except Exception:
        return None
    if not ik or len(ik) < 14:
        return None
    key = ik[:14].strip()
    return key if len(key) == 14 else None


def mol_formula(smiles_or_mol: str | Chem.Mol | None) -> Optional[str]:
    mol = smiles_or_mol if isinstance(smiles_or_mol, Chem.Mol) else mol_from_smiles(smiles_or_mol)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        f = rdMolDescriptors.CalcMolFormula(mol)
        # Strip trailing formal charge markers like '+', '-', '+2' for neutral composition comparison
        f = re.sub(r"[+-]\d*$", "", f)
        return f if f else None
    except Exception:
        return None


def parse_formula(formula: str | None) -> Optional[Dict[str, int]]:
    if not formula or not isinstance(formula, str):
        return None
    s = re.sub(r"[+-]\d*$", "", formula.strip())
    if not s:
        return None
    chunks = _FORMULA_RE.findall(s)
    if not chunks or "".join(e + n for e, n in chunks) != s:
        return None
    counts: Dict[str, int] = {}
    for elem, num in chunks:
        c = int(num) if num else 1
        if c <= 0:
            return None
        counts[elem] = counts.get(elem, 0) + c
    return counts if counts else None


def canonical_formula(counts: Dict[str, int]) -> str:
    """Hill notation canonical formula."""
    pos = {e: c for e, c in counts.items() if c > 0}
    if not pos:
        return ""
    if "C" in pos:
        order = ["C"] + (["H"] if "H" in pos else []) + sorted(e for e in pos if e not in ("C", "H"))
    else:
        order = sorted(pos.keys())
    return "".join(f"{e}{pos[e] if pos[e] > 1 else ''}" for e in order)


def normalize_formula(formula: str | None) -> Optional[str]:
    """Parse any valid formula string (ignoring trailing formal charge) into canonical Hill notation."""
    counts = parse_formula(formula)
    return canonical_formula(counts) if counts else None


def formula_to_vector(formula: str | None) -> Tuple[np.ndarray, bool]:
    """Encode formula into compact [N_ELEMENTS] int64 count vector + complete_flag."""
    vec = np.zeros(N_ELEMENTS, dtype=np.int64)
    counts = parse_formula(formula)
    if counts is None:
        return vec, False
    complete = True
    for elem, c in counts.items():
        idx = ELEMENT_TO_ID.get(elem)
        if idx is None or c >= FORMULA_MAX_COUNT:
            complete = False
            continue
        vec[idx] = c
    return vec, complete


def vector_to_formula(vec: np.ndarray) -> str:
    counts = {ELEMENTS[i]: int(c) for i, c in enumerate(vec) if int(c) > 0}
    return canonical_formula(counts)


def exact_mol_weight(smiles_or_mol: str | Chem.Mol | None) -> Optional[float]:
    mol = smiles_or_mol if isinstance(smiles_or_mol, Chem.Mol) else mol_from_smiles(smiles_or_mol)
    if mol is None:
        return None
    return float(Descriptors.ExactMolWt(mol))


def morgan_fp(
    smiles_or_mol: str | Chem.Mol | None,
    n_bits: int = 4096,
    radius: int = 2,
    as_numpy: bool = True,
):
    """ECFP4 (radius=2 Morgan) bit vector. Default 4096 bits for bridge/tani070; 2048 for eval Tanimoto."""
    mol = smiles_or_mol if isinstance(smiles_or_mol, Chem.Mol) else mol_from_smiles(smiles_or_mol)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    if not as_numpy:
        return fp
    arr = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def tanimoto_ecfp4(smiles_a: str | Chem.Mol, smiles_b: str | Chem.Mol, n_bits: int = 2048) -> float:
    """Official MassSpecGym Tanimoto uses 2048-bit ECFP4 (radius=2)."""
    fp_a = morgan_fp(smiles_a, n_bits=n_bits, radius=2, as_numpy=False)
    fp_b = morgan_fp(smiles_b, n_bits=n_bits, radius=2, as_numpy=False)
    if fp_a is None or fp_b is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def safe_encode_robust(smiles: str, canonical: bool = True) -> Optional[str]:
    """Encode SMILES to SAFE using fallback slicer chain + strict RDKit connectivity roundtrip."""
    import safe as sf

    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    canon = Chem.MolToSmiles(mol, canonical=True)
    ref_ik = inchikey14(mol)
    if ref_ik is None:
        return None

    def _valid(safe_str: str) -> bool:
        try:
            back = sf.decode(safe_str, as_mol=True)
        except Exception:
            return False
        if back is None:
            return False
        return inchikey14(back) == ref_ik

    for slicer in SLICER_CHAIN:
        try:
            out = sf.encode(canon, canonical=canonical, slicer=slicer)
        except Exception:
            continue
        if out and _valid(out):
            return out

    # Last resort: single-fragment SAFE string
    try:
        out = sf.encode(canon, canonical=canonical, slicer=None)
        if out and _valid(out):
            return out
    except Exception:
        pass
    return None


def safe_decode_to_mol(safe_str: str | None) -> Optional[Chem.Mol]:
    if not safe_str or not isinstance(safe_str, str):
        return None
    s = safe_str.strip()
    if not s:
        return None
    try:
        import safe as sf
        mol = sf.decode(s, as_mol=True)
        if mol is not None and mol.GetNumAtoms() > 0:
            return mol
    except Exception:
        pass
    # Fallback: valid SAFE is also valid dot-separated SMILES for RDKit
    try:
        mol = Chem.MolFromSmiles(s)
        if mol is not None and mol.GetNumAtoms() > 0:
            return mol
    except Exception:
        return None
    return None
