"""Clean train/data-safe BPE SAFE tokenizer + deterministic atom-to-BPE-token alignment."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from rdkit import Chem
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS: Tuple[str, ...] = ("[PAD]", "[MASK]", "[BOS]", "[EOS]", "[UNK]")

# Complete SMILES/SAFE single-character alphabet so BPE NEVER produces [UNK].
SMILES_ALPHABET: List[str] = list(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    "0123456789[]()=#@+-\\/.%:$*"
)

# Regex capturing every atom occurrence in a SMILES/SAFE string in exact RDKit atom order:
# 1) Bracket atom: [...]
# 2) Two-letter organic/common elements: Cl, Br, Si, Se, As, Na, Li, Ca, Mg, Fe, Zn, Cu, Mn, Al, Sn, Hg, Pb, Pt, Pd, Au, Ag, Bi, Ge, Te, Sb, Ga, In, Tl, Ti, Zr, Ru, Rh, Os, Ir, Ba, Sr, Cs, Rb, Be, Cd, La, Ce
# 3) Single-letter organic / aromatic atoms: B, C, N, O, P, S, F, I, b, c, n, o, p, s
_ATOM_TOKEN_RE = re.compile(
    r"\[[^\]]+\]|Cl|Br|B|C|N|O|P|S|F|I|b|c|n|o|p|s"
)


class SafeBPETokenizer:
    """Compact BPE tokenizer for SAFE strings with 0-UNK guarantee and atom alignment."""

    def __init__(self, tokenizer: Tokenizer):
        self.tok = tokenizer
        self.pad_id: int = self.tok.token_to_id("[PAD]")
        self.mask_id: int = self.tok.token_to_id("[MASK]")
        self.bos_id: int = self.tok.token_to_id("[BOS]")
        self.eos_id: int = self.tok.token_to_id("[EOS]")
        self.unk_id: int = self.tok.token_to_id("[UNK]")
        self.vocab_size: int = self.tok.get_vocab_size()

    @classmethod
    def train_from_iterator(
        cls,
        safe_iterator: Iterable[str],
        vocab_size: int = 2048,
        min_frequency: int = 2,
    ) -> "SafeBPETokenizer":
        tok = Tokenizer(models.BPE(unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Split(pattern=".", behavior="isolated")
        tok.decoder = decoders.Fuse()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=SMILES_ALPHABET,
        )
        tok.train_from_iterator(safe_iterator, trainer=trainer)
        return cls(tok)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.tok.save(str(p))

    @classmethod
    def load(cls, path: str | Path) -> "SafeBPETokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def encode(self, safe_str: str, add_special: bool = False) -> List[int]:
        ids = self.tok.encode(safe_str, add_special_tokens=False).ids
        if add_special:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def encode_with_offsets(self, safe_str: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        enc = self.tok.encode(safe_str, add_special_tokens=False)
        return list(enc.ids), list(enc.offsets)

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        special = {self.pad_id, self.mask_id, self.bos_id, self.eos_id}
        clean = [int(i) for i in ids if (not skip_special or int(i) not in special)]
        return self.tok.decode(clean, skip_special_tokens=False)

    def token_to_atoms(
        self,
        safe_str: str,
    ) -> Tuple[List[int], List[List[int]], List[bool]]:
        """Map every BPE token in `safe_str` to its owned/incident RDKit atom indices.

        Handles multi-atom BPE tokens, reused ring digits (via open/close pairing stack),
        and branch parentheses (via explicit branch parent stack) deterministically!
        Always parses `safe_str` directly so RDKit atom indices match left-to-right lexical order.
        Returns: (token_ids, token_atom_lists, is_syntax_token).
        """
        mol = Chem.MolFromSmiles(safe_str)
        if mol is None:
            raise ValueError(f"Cannot parse SAFE string with RDKit: {safe_str!r}")

        atom_spans = [(m.start(), m.end()) for m in _ATOM_TOKEN_RE.finditer(safe_str)]
        n_atoms = mol.GetNumAtoms()
        if len(atom_spans) != n_atoms:
            raise ValueError(
                f"Atom-span mismatch ({len(atom_spans)} vs RDKit {n_atoms}) for SAFE: {safe_str!r}"
            )

        ids, offsets = self.encode_with_offsets(safe_str)
        n_tok = len(ids)
        owned: List[List[int]] = [[] for _ in range(n_tok)]
        for atom_idx, (a_start, a_end) in enumerate(atom_spans):
            for t_idx, (t_start, t_end) in enumerate(offsets):
                if t_end > a_start and t_start < a_end:
                    owned[t_idx].append(atom_idx)

        is_syntax = [len(lst) == 0 for lst in owned]

        # Walk safe_str left-to-right with branch stack and open-ring stack so:
        # 1) A ring digit after `)` attaches to the branch-parent atom (NOT the last atom in branch!)
        # 2) Reused ring labels pair ONLY each open with its matching close!
        atom_start_map = {a_start: (a_end, idx) for idx, (a_start, a_end) in enumerate(atom_spans)}
        branch_stack: List[int] = []
        open_rings: Dict[str, Tuple[int, int, int]] = {}  # label -> (open_start, open_end, atom_idx)
        ring_span_atoms: List[Tuple[int, int, List[int]]] = []

        cur_atom = -1
        pos = 0
        L = len(safe_str)
        while pos < L:
            if pos in atom_start_map:
                a_end, a_idx = atom_start_map[pos]
                cur_atom = a_idx
                pos = a_end
                continue
            ch = safe_str[pos]
            if ch == "(":
                branch_stack.append(cur_atom)
                pos += 1
            elif ch == ")":
                if branch_stack:
                    cur_atom = branch_stack.pop()
                pos += 1
            elif ch == ".":
                branch_stack.clear()
                cur_atom = -1
                pos += 1
            elif ch == "%" and pos + 2 < L and safe_str[pos + 1 : pos + 3].isdigit():
                label = safe_str[pos : pos + 3]
                r_end = pos + 3
                if label in open_rings:
                    os_, oe_, oa = open_rings.pop(label)
                    pair = [a for a in (oa, cur_atom) if a >= 0]
                    ring_span_atoms.append((os_, oe_, pair))
                    ring_span_atoms.append((pos, r_end, pair))
                else:
                    open_rings[label] = (pos, r_end, cur_atom)
                pos = r_end
            elif ch.isdigit():
                label = ch
                r_end = pos + 1
                if label in open_rings:
                    os_, oe_, oa = open_rings.pop(label)
                    pair = [a for a in (oa, cur_atom) if a >= 0]
                    ring_span_atoms.append((os_, oe_, pair))
                    ring_span_atoms.append((pos, r_end, pair))
                else:
                    open_rings[label] = (pos, r_end, cur_atom)
                pos = r_end
            else:
                pos += 1

        # Any unmatched ring label still gets its own atom
        for os_, oe_, oa in open_rings.values():
            if oa >= 0:
                ring_span_atoms.append((os_, oe_, [oa]))

        for t_idx, (t_start, t_end) in enumerate(offsets):
            if not is_syntax[t_idx]:
                continue
            incident: List[int] = []
            for rs, re_, pair in ring_span_atoms:
                if re_ > t_start and rs < t_end:
                    for a in pair:
                        if a not in incident:
                            incident.append(a)
            if not incident:
                for left in range(t_idx - 1, -1, -1):
                    if not is_syntax[left] and owned[left]:
                        incident.append(owned[left][-1])
                        break
                for right in range(t_idx + 1, n_tok):
                    if not is_syntax[right] and owned[right]:
                        if owned[right][0] not in incident:
                            incident.append(owned[right][0])
                        break
            owned[t_idx] = incident

        return ids, owned, is_syntax

    def compute_vocab_heavy_atom_table(self):
        """Precompute exact [vocab_size, N_ELEMENTS] heavy-atom count table (H column = 0) for every BPE token.

        Handles all 2-letter elements inside brackets (including Co, Ni, Cr, Mn, etc. BEFORE single-letter C/N),
        aromatic organic symbols (b,c,n,o,p,s), and rare unbalanced bracket tokens without skipping other atoms
        in the same token. Bare single-char `l`/`r` are tagged as Cl/Br so they can never appear when Cl/Br == 0.
        """
        import numpy as np
        from .constants import ELEMENT_TO_ID, N_ELEMENTS

        table = np.zeros((self.vocab_size, N_ELEMENTS), dtype=np.int64)
        special_ids = {self.pad_id, self.mask_id, self.bos_id, self.eos_id, self.unk_id}
        two_letter = (
            "Cl|Br|Si|Se|As|Na|Li|Ca|Mg|Fe|Zn|Cu|Mn|Al|Sn|Hg|Pb|Pt|Pd|Au|Ag|Bi|Ge|Te|Sb|"
            "Ga|In|Tl|Ti|Zr|Ru|Rh|Os|Ir|Ba|Sr|Cs|Rb|Be|Cd|La|Ce|Co|Ni|Cr|Mo|Sc|Hf|Ta|Re|"
            "Tc|Nb|In|Nd|Sm|Eu|Gd|Tb|Dy|Ho|Er|Tm|Yb|Lu|Th|Pa|Np|Pu|Am|Cm|Bk|Cf|Kr|Xe|Ne|Ar|He"
        )
        br_elem_re = re.compile(rf"^\[\d*({two_letter}|B|C|N|O|P|S|F|I|K|V|W|Y|U|H|b|c|n|o|p|s)")
        unbal_re = re.compile(rf"\[(\d*)({two_letter}|B|C|N|O|P|S|F|I|K|V|W|Y|U|H|b|c|n|o|p|s)")
        arom_map = {"b": "B", "c": "C", "n": "N", "o": "O", "p": "P", "s": "S"}

        for tid in range(self.vocab_size):
            if tid in special_ids:
                continue
            s = self.tok.id_to_token(tid)
            if not s:
                continue
            if s == "l":
                table[tid, ELEMENT_TO_ID["Cl"]] = 1
                continue
            if s == "r":
                table[tid, ELEMENT_TO_ID["Br"]] = 1
                continue
            # Scan balanced bracket atoms + unclosed trailing bracket atom + ordinary SMILES atoms without skipping!
            pos = 0
            n_s = len(s)
            while pos < n_s:
                if s[pos] == "[":
                    close_i = s.find("]", pos + 1)
                    if close_i != -1:
                        chunk = s[pos : close_i + 1]
                        bm = br_elem_re.match(chunk)
                        if bm:
                            el = arom_map.get(bm.group(1), bm.group(1))
                            if el != "H" and el in ELEMENT_TO_ID:
                                table[tid, ELEMENT_TO_ID[el]] += 1
                        pos = close_i + 1
                    else:
                        # Unclosed trailing bracket fragment (e.g., '[C@@', '[nH', '[O')
                        um = unbal_re.match(s[pos:])
                        if um:
                            el = arom_map.get(um.group(2), um.group(2))
                            if el != "H" and el in ELEMENT_TO_ID:
                                table[tid, ELEMENT_TO_ID[el]] += 1
                        break
                elif s[pos] == "]":
                    pos += 1
                else:
                    # Handle leading fragment of a closing bracket token like 'H]' or '+]' -> skip until after ']'
                    if pos == 0 and "]" in s and (s.find("[") == -1 or s.find("]") < s.find("[")):
                        pos = s.find("]") + 1
                        continue
                    m = _ATOM_TOKEN_RE.match(s, pos)
                    if m:
                        tok_str = m.group(0)
                        el = arom_map.get(tok_str, tok_str)
                        if el != "H" and el in ELEMENT_TO_ID:
                            table[tid, ELEMENT_TO_ID[el]] += 1
                        pos = m.end()
                    else:
                        pos += 1
        table[:, ELEMENT_TO_ID["H"]] = 0
        return table


def project_atom_scores_to_safe_tokens(
    atom_scores: Sequence[float],
    token_atoms: Sequence[Sequence[int]],
    is_syntax_token: Optional[Sequence[bool]] = None,
) -> List[float]:
    """Project normalized atom scores [-1, 1] onto BPE SAFE tokens.

    - Atom-owning BPE tokens take the mean score of their owned atoms.
    - Syntax/ring-closure tokens take the minimum score of their incident atoms so broken
      rings/attachments are preferentially remasked together with inconsistent fragments.
    """
    out: List[float] = []
    for i, atoms in enumerate(token_atoms):
        if not atoms:
            out.append(0.0)
            continue
        vals = [float(atom_scores[a]) for a in atoms]
        if is_syntax_token is not None and is_syntax_token[i]:
            out.append(min(vals))
        else:
            out.append(sum(vals) / len(vals))
    return out
