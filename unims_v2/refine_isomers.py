"""UniMS-Refine: Attribution-Guided Formula-Exact Constitutional Isomer Refinement.

Exploits UniMS 3.0's unique unified bidirectional architecture (ZERO external tools!):
  Given Top-K Round-1 exact-formula drafts AND per-atom spectral support scores `atom_support`
  computed internally by UniMS's own Peak<->Atom MaxSim + Exact-Mass DAG-3 Simulator:
    1. Identifies LOW-support (spectrally unsupported / likely mispositioned) atoms & substituents
       while preserving HIGH-support (peak-verified) core substructures.
    2. Generates strictly formula-conserving, neutral, RDKit-sanitized constitutional isomer neighbors via
       four exact valence- & hydrogen-preserving chemical graph moves:
         (a) Substituent migration (regioisomer shift across H-bearing attachment sites, incl. aromatic [nH])
         (b) Linker reversal (e.g. ester -C(=O)-O- <-> -O-C(=O)-, amide, tertiary amide, thio/oxo flips)
         (c) Same-valence heteroatom swap (e.g. ring N <-> CH, O <-> NH/CH2 with H balance)
         (d) Allylic / non-aromatic double-bond migration (C=C-CH <-> CH-C=C)
    3. Ranks the expanded exact-formula neighborhood jointly with UniMS's unified 5-signal verifier
       (Forward Exact-Mass Sim + Inverse MaxSim + SpecFP Posterior + Canonical AR LogP)!
"""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

import numpy as np
from rdkit import Chem, RDLogger

from unims_v2.chem import inchikey14, mol_formula, mol_from_smiles

RDLogger.DisableLog("rdApp.*")


def _is_neutral_unlabeled(mol: Chem.Mol) -> bool:
    """Enforce strictly neutral, non-radical, unlabeled (isotope == 0) organic graphs."""
    for a in mol.GetAtoms():
        if a.GetFormalCharge() != 0 or a.GetIsotope() != 0 or a.GetNumRadicalElectrons() != 0:
            return False
    return True


def _try_sanitize_formula(rw: Chem.RWMol, target_formula: str, seen_iks: Set[str], out: List[str]) -> None:
    """Sanitize candidate RWMol, verify EXACT neutral unlabeled formula & uniqueness, append canonical 2D SMILES."""
    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        if mol.GetNumAtoms() == 0:
            return
        # Reject disconnected fragments
        if len(Chem.GetMolFrags(mol)) != 1:
            return
        if not _is_neutral_unlabeled(mol):
            return
        if mol_formula(mol) != target_formula:
            return
        ik = inchikey14(mol)
        if not ik or ik in seen_iks:
            return
        csmi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        if not csmi:
            return
        seen_iks.add(ik)
        out.append(csmi)
    except Exception:
        return


def _move_substituent_migration(
    mol: Chem.Mol,
    target_formula: str,
    atom_support: Optional[np.ndarray],
    seen_iks: Set[str],
    out: List[str],
    max_moves: int = 40,
) -> None:
    """Move an exocyclic single-bonded substituent (<= 6 heavy atoms) from site u to another H-bearing site w."""
    n_atoms = mol.GetNumAtoms()
    if n_atoms < 3 or max_moves <= 0:
        return
    has_sup = atom_support is not None and len(atom_support) == n_atoms
    # Collect non-ring single bonds (u, v) prioritizing spectrally unsupported endpoints
    cand_bonds: List[Tuple[float, int, int]] = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        sup = float(min(atom_support[u], atom_support[v])) if has_sup else 0.5
        cand_bonds.append((sup, u, v))
    cand_bonds.sort(key=lambda x: x[0])

    # Precompute atoms with >= 1 implicit/explicit H available to swap with the migrating substituent
    h_sites = [i for i in range(n_atoms) if mol.GetAtomWithIdx(i).GetTotalNumHs() >= 1]
    if not h_sites:
        return

    emitted = 0
    for _, u, v in cand_bonds[:16]:
        if emitted >= max_moves:
            break
        rw_split = Chem.RWMol(mol)
        rw_split.RemoveBond(u, v)
        frags = Chem.GetMolFrags(rw_split.GetMol())
        if len(frags) != 2:
            continue
        f0, f1 = set(frags[0]), set(frags[1])
        # Pick smaller component as substituent; try BOTH directions when sizes are equal (atom-order invariant!)
        if len(f0) < len(f1):
            orientations = [(f0, f1)]
        elif len(f1) < len(f0):
            orientations = [(f1, f0)]
        else:
            orientations = [(f0, f1), (f1, f0)]

        for sub_set, core_set in orientations:
            if emitted >= max_moves:
                break
            if len(sub_set) > 6 or len(core_set) < 2:
                continue
            sub_root, old_anchor = (u, v) if u in sub_set else (v, u)

            # Try re-attaching sub_root to other H-bearing atoms in core_set (preferring low-support core sites!)
            targets = [w for w in h_sites if w in core_set and w != old_anchor]
            if has_sup:
                targets.sort(key=lambda w: float(atom_support[w]))
            orig_old = mol.GetAtomWithIdx(old_anchor)
            old_is_arom_np = (orig_old.GetAtomicNum() in (7, 15) and orig_old.GetIsAromatic())
            for w in targets[:8]:
                if emitted >= max_moves:
                    break
                rw = Chem.RWMol(mol)
                rw.RemoveBond(old_anchor, sub_root)
                rw.AddBond(w, sub_root, Chem.BondType.SINGLE)
                # Update H counts on old_anchor (gained 1 H) and w (lost 1 H); preserve sub_root's degree & H!
                at_old = rw.GetAtomWithIdx(old_anchor)
                at_old.SetNoImplicit(False)
                if old_is_arom_np:
                    at_old.SetNumExplicitHs(int(orig_old.GetTotalNumHs()) + 1)
                else:
                    at_old.SetNumExplicitHs(0)
                at_w = rw.GetAtomWithIdx(w)
                at_w.SetNoImplicit(False)
                at_w.SetNumExplicitHs(0)
                before = len(out)
                _try_sanitize_formula(rw, target_formula, seen_iks, out)
                if len(out) > before:
                    emitted += 1


def _move_linker_flip(
    mol: Chem.Mol,
    target_formula: str,
    atom_support: Optional[np.ndarray],
    seen_iks: Set[str],
    out: List[str],
    max_moves: int = 16,
) -> None:
    """Reverse an acyclic 2-atom internal linker A-X-Y-B -> A-Y-X-B (esters, amides, tertiary amides, oxo/thio)."""
    n_atoms = mol.GetNumAtoms()
    if n_atoms < 4 or max_moves <= 0:
        return
    has_sup = atom_support is not None and len(atom_support) == n_atoms
    cands: List[Tuple[float, int, int, int, int]] = []
    seen_quads: Set[Tuple[int, int, int, int]] = set()
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        x = bond.GetBeginAtomIdx()
        y = bond.GetEndAtomIdx()
        ax = mol.GetAtomWithIdx(x)
        ay = mol.GetAtomWithIdx(y)
        # Collect non-ring single-bond external neighbors of x (not y) and y (not x)
        nx_ext = [
            nb.GetIdx() for nb in ax.GetNeighbors()
            if nb.GetIdx() != y and not mol.GetBondBetweenAtoms(x, nb.GetIdx()).IsInRing()
            and mol.GetBondBetweenAtoms(x, nb.GetIdx()).GetBondType() == Chem.BondType.SINGLE
        ]
        ny_ext = [
            nb.GetIdx() for nb in ay.GetNeighbors()
            if nb.GetIdx() != x and not mol.GetBondBetweenAtoms(y, nb.GetIdx()).IsInRing()
            and mol.GetBondBetweenAtoms(y, nb.GetIdx()).GetBondType() == Chem.BondType.SINGLE
        ]
        if not nx_ext or not ny_ext:
            continue
        sup = float(0.5 * (atom_support[x] + atom_support[y])) if has_sup else 0.5
        for a in nx_ext:
            for b in ny_ext:
                if a == b or mol.GetBondBetweenAtoms(a, y) is not None or mol.GetBondBetweenAtoms(b, x) is not None:
                    continue
                qkey = (a, x, y, b) if (a, x) < (b, y) else (b, y, x, a)
                if qkey in seen_quads:
                    continue
                seen_quads.add(qkey)
                cands.append((sup, a, x, y, b))
    cands.sort(key=lambda t: t[0])

    emitted = 0
    for _, a, x, y, b in cands[:20]:
        if emitted >= max_moves:
            break
        rw = Chem.RWMol(mol)
        rw.RemoveBond(a, x)
        rw.RemoveBond(y, b)
        rw.AddBond(a, y, Chem.BondType.SINGLE)
        rw.AddBond(x, b, Chem.BondType.SINGLE)
        before = len(out)
        _try_sanitize_formula(rw, target_formula, seen_iks, out)
        if len(out) > before:
            emitted += 1


def _move_heteroatom_swap(
    mol: Chem.Mol,
    target_formula: str,
    atom_support: Optional[np.ndarray],
    seen_iks: Set[str],
    out: List[str],
    max_moves: int = 20,
) -> None:
    """Swap identities of two distinct heavy atoms (e.g. ring N <-> CH, O <-> NH/CH2) preserving exact formula."""
    n_atoms = mol.GetNumAtoms()
    if n_atoms < 3 or max_moves <= 0:
        return
    has_sup = atom_support is not None and len(atom_support) == n_atoms
    elig = [
        i for i in range(n_atoms)
        if mol.GetAtomWithIdx(i).GetAtomicNum() in (6, 7, 8, 16)
        and mol.GetAtomWithIdx(i).GetFormalCharge() == 0
    ]
    if len(elig) < 2:
        return
    heteros = [i for i in elig if mol.GetAtomWithIdx(i).GetAtomicNum() != 6]
    if not heteros:
        return
    pairs: List[Tuple[float, int, int]] = []
    for u in heteros:
        au = mol.GetAtomWithIdx(u)
        zu = au.GetAtomicNum()
        for v in elig:
            if v == u:
                continue
            av = mol.GetAtomWithIdx(v)
            zv = av.GetAtomicNum()
            if zv == zu:
                continue
            # Deduplicate unordered hetero-hetero pairs so (N, O) and (O, N) don't both consume budget!
            if zv != 6 and v < u:
                continue
            if au.IsInRing() != av.IsInRing():
                continue
            sup = float(0.5 * (atom_support[u] + atom_support[v])) if has_sup else 0.5
            pairs.append((sup, u, v))
    pairs.sort(key=lambda t: t[0])

    emitted = 0
    for _, u, v in pairs[:40]:
        if emitted >= max_moves:
            break
        orig_u = mol.GetAtomWithIdx(u)
        orig_v = mol.GetAtomWithIdx(v)
        zu, zv = orig_u.GetAtomicNum(), orig_v.GetAtomicNum()
        # Try explicit-H = 0 first, plus explicit-H = 1 on aromatic N/P (e.g. indole [nH] <-> isoindole [nH])
        exp_trials = [(0, 0)]
        if orig_u.GetIsAromatic() and zv in (7, 15):
            exp_trials.append((1, 0))
        if orig_v.GetIsAromatic() and zu in (7, 15):
            exp_trials.append((0, 1))
        for hu, hv in exp_trials:
            if emitted >= max_moves:
                break
            rw = Chem.RWMol(mol)
            au = rw.GetAtomWithIdx(u)
            av = rw.GetAtomWithIdx(v)
            au.SetAtomicNum(zv)
            av.SetAtomicNum(zu)
            au.SetNoImplicit(False)
            au.SetNumExplicitHs(hu)
            av.SetNoImplicit(False)
            av.SetNumExplicitHs(hv)
            before = len(out)
            _try_sanitize_formula(rw, target_formula, seen_iks, out)
            if len(out) > before:
                emitted += 1
                break


def _move_double_bond_shift(
    mol: Chem.Mol,
    target_formula: str,
    atom_support: Optional[np.ndarray],
    seen_iks: Set[str],
    out: List[str],
    max_moves: int = 12,
) -> None:
    """Allylic double-bond shift A=B-C(H) -> A(H)-B=C (strictly formula-exact & attribution-ordered)."""
    n_atoms = mol.GetNumAtoms()
    if n_atoms < 3 or max_moves <= 0:
        return
    has_sup = atom_support is not None and len(atom_support) == n_atoms
    cands: List[Tuple[float, int, int, int]] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE or bond.GetIsAromatic():
            continue
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        for b_mid, b_end in ((u, v), (v, u)):
            for nb in mol.GetAtomWithIdx(b_mid).GetNeighbors():
                w = nb.GetIdx()
                if w == b_end:
                    continue
                b2 = mol.GetBondBetweenAtoms(b_mid, w)
                if b2 is None or b2.GetBondType() != Chem.BondType.SINGLE or b2.GetIsAromatic():
                    continue
                if mol.GetAtomWithIdx(w).GetTotalNumHs() < 1:
                    continue
                sup = float(min(atom_support[b_mid], atom_support[b_end], atom_support[w])) if has_sup else 0.5
                cands.append((sup, b_mid, b_end, w))
    cands.sort(key=lambda t: t[0])

    emitted = 0
    for _, b_mid, b_end, w in cands:
        if emitted >= max_moves:
            break
        rw = Chem.RWMol(mol)
        rw.GetBondBetweenAtoms(b_mid, b_end).SetBondType(Chem.BondType.SINGLE)
        rw.GetBondBetweenAtoms(b_mid, w).SetBondType(Chem.BondType.DOUBLE)
        for idx_fix in (b_mid, b_end, w):
            at = rw.GetAtomWithIdx(idx_fix)
            at.SetNoImplicit(False)
            at.SetNumExplicitHs(0)
        before = len(out)
        _try_sanitize_formula(rw, target_formula, seen_iks, out)
        if len(out) > before:
            emitted += 1


def generate_attribution_guided_isomers(
    draft_smiles: str,
    target_formula: str,
    atom_support: Optional[np.ndarray] = None,
    existing_iks: Optional[Set[str]] = None,
    max_neighbors: int = 64,
) -> List[str]:
    """Generate up to `max_neighbors` strictly formula-exact, neutral, sanitized constitutional isomers of `draft_smiles`."""
    if max_neighbors <= 0:
        return []
    mol = mol_from_smiles(draft_smiles)
    if mol is None or mol.GetNumAtoms() < 3 or len(Chem.GetMolFrags(mol)) != 1:
        return []
    if not _is_neutral_unlabeled(mol) or mol_formula(mol) != target_formula:
        return []
    seen: Set[str] = set(existing_iks) if existing_iks is not None else set()
    d_ik = inchikey14(mol)
    if d_ik:
        seen.add(d_ik)

    out: List[str] = []
    _move_substituent_migration(
        mol, target_formula, atom_support, seen, out,
        max_moves=min(max_neighbors, max(1, max_neighbors // 2)),
    )
    if len(out) < max_neighbors:
        rem = max_neighbors - len(out)
        _move_linker_flip(
            mol, target_formula, atom_support, seen, out,
            max_moves=min(rem, max(1, max_neighbors // 4)),
        )
    if len(out) < max_neighbors:
        rem = max_neighbors - len(out)
        _move_heteroatom_swap(
            mol, target_formula, atom_support, seen, out,
            max_moves=min(rem, max(1, max_neighbors // 4)),
        )
    if len(out) < max_neighbors:
        rem = max_neighbors - len(out)
        _move_double_bond_shift(
            mol, target_formula, atom_support, seen, out,
            max_moves=min(rem, max(1, max_neighbors // 6)),
        )
    return out[:max_neighbors]
