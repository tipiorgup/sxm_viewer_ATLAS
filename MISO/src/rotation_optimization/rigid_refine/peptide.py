"""
peptide.py: peptide bookkeeping for the rigid REFINE.

The peptide atoms are free particles in the rigid REFINE.  This module finds,
in the exported molecule, what the restraints and the report need:

    residues      one entry per residue of the yaml, in sequence order:
                  Calpha, backbone N and carbonyl C, side chain atoms, the
                  atoms of its functional point, and its two STM targets
                  (Calpha circle, functional circle).
    functional    the point that is held on the functional circle is the one
                  the builder already uses (AA_FUNCTIONAL_GROUPS): Lys amine N,
                  Ser/Thr/Tyr hydroxyl O, Asn/Gln amide N, Asp/Glu carboxyl C,
                  Cys S, Arg guanidinium C, ring centroid for Phe/Trp/His/Pro;
                  residues without one (Ala, Val, Leu, Ile, Met) use the
                  centroid of their side chain heavy atoms; Gly has none.
    chirality     for every residue with a side chain, the signed volume
                  V = (N - CA) . ((C - CA) x (CB - CA)).  It is positive for an
                  L amino acid (about 2.3 to 2.4 A^3) and negative for D; near
                  zero the Calpha is flat and has no defined hand.

Everything works on the molecule's topology; the circles are only used to
check the mapping and as targets.
"""

from typing import Dict, List, Optional, Sequence

import numpy as np
from rdkit import Chem

from ..structure.peptide_building import AA_FUNCTIONAL_GROUPS

L_VOLUME_MIN = 1.0      # A^3; an L residue is held at V >= this (L is about 2.35)
FLAT_VOLUME = 0.5       # A^3; |V| below this: the Calpha is flat, its hand is undefined

# Largest distance (A) from the Calpha to the functional point defined below,
# over 300 RDKit conformers of Ace-X-NMe per residue type (rounded up to 0.1).
SIDE_CHAIN_REACH = {'Ala': 1.6, 'Val': 2.0, 'Leu': 2.7, 'Ile': 2.5, 'Met': 3.4, 'Phe': 3.9,
                    'Trp': 4.5, 'Ser': 2.5, 'Thr': 2.5, 'Tyr': 6.6, 'Cys': 2.9, 'Asn': 3.9,
                    'Gln': 5.1, 'Asp': 2.6, 'Glu': 3.9, 'Lys': 6.3, 'Arg': 6.3, 'His': 3.7,
                    'Pro': 1.9}
CA_SPACING_MAX = 3.9    # A; consecutive Calpha of a trans peptide are 3.8 A apart


def check_peptide_input(residues_spec, bonded_sugars=None, r0_ca=0.0, r0_func=0.0):
    """
    Warn, before building, about circles the peptide cannot satisfy.

    residues_spec : peptide_data['experimental_data'] (aa, ca_position,
        functional_position per residue, sequence order).
    bonded_sugars : {residue index: (sugar name, (x, y) of its circle)} for
        residues glycosylated on their side chain.
    r0_ca, r0_func : restraint radii; a gap is only reported when it exceeds
        what the radii can absorb.

    Returns a list of warning strings (also printed).
    """
    out = []
    xy = [np.asarray(r['ca_position'][:2], dtype=float) for r in residues_spec]
    for k in range(len(xy) - 1):
        d = float(np.linalg.norm(xy[k + 1] - xy[k]))
        pair = f"Calpha circles of {residues_spec[k]['aa']}{k} and {residues_spec[k + 1]['aa']}{k + 1}"
        if d > CA_SPACING_MAX + 2.0 * r0_ca:
            out.append(f"{pair} are {d:.2f} A apart; consecutive Calpha cannot be more than "
                       f"{CA_SPACING_MAX:.1f} A apart, even with {2 * r0_ca:.1f} A of restraint "
                       f"tolerance: residues missing between them, or a stretched backbone")
        elif d > CA_SPACING_MAX:
            out.append(f"{pair} are {d:.2f} A apart (consecutive Calpha: {CA_SPACING_MAX:.1f} A at "
                       f"most); only met by using {d - CA_SPACING_MAX:.1f} A of the "
                       f"{2 * r0_ca:.1f} A restraint tolerance, expect stretched peptide bonds")
    for k, r in enumerate(residues_spec):
        f = r.get('functional_position')
        if f is None:
            continue
        reach = SIDE_CHAIN_REACH.get(r['aa'])
        d = float(np.linalg.norm(np.asarray(f[:2], dtype=float) - xy[k]))
        if reach is None:
            out.append(f"{r['aa']}{k} has a functional circle but no side chain to hold on it")
        elif d > reach + r0_ca + r0_func:
            out.append(f"functional circle of {r['aa']}{k} is {d:.2f} A from its Calpha circle; "
                       f"the side chain reaches {reach:.1f} A (plus {r0_ca + r0_func:.1f} A of "
                       f"restraint tolerance): it cannot be met")
        elif d > reach:
            out.append(f"functional circle of {r['aa']}{k} is {d:.2f} A from its Calpha circle; "
                       f"the side chain reaches {reach:.1f} A, so it is only met by using "
                       f"{d - reach:.1f} A of the {r0_ca + r0_func:.1f} A restraint tolerance")
        if bonded_sugars and k in bonded_sugars:
            name, s_xy = bonded_sugars[k]
            s_xy = np.asarray(s_xy[:2], dtype=float)
            d_ca, d_f = float(np.linalg.norm(s_xy - xy[k])), float(np.linalg.norm(s_xy - np.asarray(f[:2])))
            if d_f > d_ca + 1.0:
                out.append(f"functional circle of {r['aa']}{k} is on the far side from {name}, "
                           f"which is bonded to that side chain ({d_f:.2f} A from the sugar "
                           f"circle against {d_ca:.2f} A for the Calpha): the bond will pull the "
                           f"side chain away from its circle")
    if out:
        print("\n  ! Peptide input check:")
        for w in out:
            print(f"    ! {w}")
    return out


def signed_volume(pos, n, ca, c, cb):
    a, b, d = pos[n] - pos[ca], pos[c] - pos[ca], pos[cb] - pos[ca]
    return float(np.dot(a, np.cross(b, d)))


def _carbonyl_c(mol, atom):
    return atom.GetSymbol() == 'C' and any(
        b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(atom).GetSymbol() == 'O'
        for b in atom.GetBonds())


def _backbone(mol, ca):
    n_idx = c_idx = None
    for nb in mol.GetAtomWithIdx(ca).GetNeighbors():
        if nb.GetSymbol() == 'N' and n_idx is None:
            n_idx = nb.GetIdx()
        elif _carbonyl_c(mol, nb):
            c_idx = nb.GetIdx()
    return n_idx, c_idx


def _calpha_candidates(mol, excluded):
    patt = Chem.MolFromSmarts('[#7]-[#6X4]-[#6](=[#8])')
    return sorted({t[1] for t in mol.GetSubstructMatches(patt) if t[1] not in excluded})


def _chain_order(mol, cas):
    """Calphas in N to C order, following Calpha-C(=O)-N-Calpha links.
    Returns None when the links do not form a single open chain."""
    cas_set = set(cas)
    nxt = {}
    for ca in cas:
        _, c = _backbone(mol, ca)
        if c is None:
            continue
        for nb in mol.GetAtomWithIdx(c).GetNeighbors():
            if nb.GetSymbol() != 'N':
                continue
            for nn in nb.GetNeighbors():
                if nn.GetIdx() in cas_set and nn.GetIdx() != ca:
                    nxt[ca] = nn.GetIdx()
    has_prev = set(nxt.values())
    starts = [ca for ca in cas if ca not in has_prev]
    if len(starts) != 1:
        return None
    order, cur = [starts[0]], starts[0]
    while cur in nxt and len(order) <= len(cas):
        cur = nxt[cur]
        order.append(cur)
    return order if len(order) == len(cas) else None


def _side_chain(mol, ca, n_idx, c_idx, excluded):
    """Heavy side chain atoms reached from the Calpha without crossing the
    backbone N, the carbonyl C or any excluded (sugar bead) atom."""
    blocked = {ca, n_idx, c_idx} | set(excluded)
    roots = [nb.GetIdx() for nb in mol.GetAtomWithIdx(ca).GetNeighbors()
             if nb.GetIdx() not in blocked and nb.GetSymbol() != 'H']
    seen, stack, out = set(blocked), list(roots), []
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
        stack += [nb.GetIdx() for nb in mol.GetAtomWithIdx(x).GetNeighbors()
                  if nb.GetSymbol() != 'H' and nb.GetIdx() not in seen]
    return out, (roots[0] if roots else None)


def _functional_atoms(mol, aa, side):
    """Atoms whose centroid is the residue's functional point (see module doc)."""
    if not side:
        return [], None
    kind = AA_FUNCTIONAL_GROUPS.get(aa)
    sym = {i: mol.GetAtomWithIdx(i).GetSymbol() for i in side}
    side_set = set(side)
    pick = []
    if kind == 'amine_n':
        pick = [i for i in side if sym[i] == 'N']
    elif kind == 'hydroxyl_o':
        pick = [i for i in side if sym[i] == 'O'
                and not any(b.GetBondTypeAsDouble() == 2.0 for b in mol.GetAtomWithIdx(i).GetBonds())]
    elif kind == 'amide_n':
        pick = [i for i in side if sym[i] == 'N'
                and any(_carbonyl_c(mol, nb) for nb in mol.GetAtomWithIdx(i).GetNeighbors())]
    elif kind == 'carboxyl_c':
        pick = [i for i in side if sym[i] == 'C'
                and sum(1 for nb in mol.GetAtomWithIdx(i).GetNeighbors() if nb.GetSymbol() == 'O') == 2]
    elif kind == 'thiol_s':
        pick = [i for i in side if sym[i] == 'S']
    elif kind == 'guanidinium_c':
        pick = [i for i in side if sym[i] == 'C'
                and sum(1 for nb in mol.GetAtomWithIdx(i).GetNeighbors() if nb.GetSymbol() == 'N') == 3]
    elif kind == 'ring_centroid':
        pick = [i for i in side if mol.GetAtomWithIdx(i).IsInRing()]
    if not pick:
        kind, pick = 'side_chain_centroid', list(side)
    return pick, kind


def find_residues(mol, residues_spec: Sequence[Dict], excluded=(), verbose=True) -> List[Dict]:
    """
    Map the yaml residues onto the molecule.

    residues_spec : one dict per residue in sequence order with 'aa',
        'ca_position' ([x, y, ...]) and 'functional_position' ([x, y, ...] or
        None), i.e. peptide_data['experimental_data'].
    excluded : atom indices that are not peptide (sugar bead atoms).

    Calphas are ordered along the backbone (N to C); when that fails (cyclic
    or broken chain) each residue takes the nearest unused Calpha to its
    circle.  Returns [] when the counts do not match.
    """
    excluded = set(int(i) for i in excluded)
    pos = mol.GetConformer().GetPositions()
    cas = _calpha_candidates(mol, excluded)
    if len(cas) != len(residues_spec):
        if verbose:
            print(f"  ! peptide: {len(cas)} Calpha found for {len(residues_spec)} residues; "
                  f"no peptide restraints")
        return []
    order = _chain_order(mol, cas)
    how = 'backbone order'
    if order is None:
        how = 'nearest circle'
        order, free = [], list(cas)
        for spec in residues_spec:
            t = np.asarray(spec['ca_position'][:2], dtype=float)
            j = min(free, key=lambda a: np.linalg.norm(pos[a, :2] - t))
            order.append(j)
            free.remove(j)
    out = []
    for k, (ca, spec) in enumerate(zip(order, residues_spec)):
        n_idx, c_idx = _backbone(mol, ca)
        side, cb = _side_chain(mol, ca, n_idx, c_idx, excluded)
        func_atoms, kind = _functional_atoms(mol, spec['aa'], side)
        fpos = spec.get('functional_position')
        out.append({'k': k, 'aa': spec['aa'], 'label': f"{spec['aa']}{k}",
                    'ca': ca, 'n': n_idx, 'c': c_idx, 'cb': cb, 'side': side,
                    'func_atoms': func_atoms, 'func_kind': kind,
                    'ca_xy': np.asarray(spec['ca_position'][:2], dtype=float),
                    'func_xy': None if fpos is None else np.asarray(fpos[:2], dtype=float)})
    if verbose:
        offs = [float(np.linalg.norm(pos[r['ca'], :2] - r['ca_xy'])) for r in out]
        print(f"  Peptide: {len(out)} residues mapped by {how}; Calpha start offsets "
              f"{min(offs):.2f} to {max(offs):.2f} A from their circles")
    return out


def chirality_quads(residues, free_atoms) -> List[tuple]:
    """(n, ca, c, cb) for every residue with a side chain whose four atoms are free."""
    free = set(free_atoms)
    return [(r['n'], r['ca'], r['c'], r['cb']) for r in residues
            if None not in (r['n'], r['c'], r['cb'])
            and all(a in free for a in (r['n'], r['ca'], r['c'], r['cb']))]


def _dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / (np.linalg.norm(b1) + 1e-12)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1n, v), w), np.dot(v, w))))


def peptide_report(mol, pos, residues) -> Dict:
    """Per residue Calpha and functional drift (xy, from the circles), hand
    (L/D from the signed volume) and the backbone geometry: longest bond
    between two peptide heavy atoms and the omega of every peptide bond."""
    rows = []
    for r in residues:
        f_off = None
        if r['func_xy'] is not None and r['func_atoms']:
            f_off = float(np.linalg.norm(pos[r['func_atoms'], :2].mean(axis=0) - r['func_xy']))
        hand, vol = None, None
        if None not in (r['n'], r['c'], r['cb']):
            vol = signed_volume(pos, r['n'], r['ca'], r['c'], r['cb'])
            hand = 'L' if vol > FLAT_VOLUME else ('D' if vol < -FLAT_VOLUME else 'flat')
        rows.append({'residue': r['label'], 'aa': r['aa'],
                     'ca_drift': float(np.linalg.norm(pos[r['ca'], :2] - r['ca_xy'])),
                     'func_drift': f_off, 'func_kind': r['func_kind'] if r['func_xy'] is not None else None,
                     'hand': hand, 'volume': vol, 'z': float(pos[r['ca'], 2])})
    pep = set()
    for r in residues:
        pep.update(a for a in (r['ca'], r['n'], r['c']) if a is not None)
        pep.update(r['side'])
        if r['c'] is not None:
            pep.update(nb.GetIdx() for nb in mol.GetAtomWithIdx(r['c']).GetNeighbors()
                       if nb.GetSymbol() != 'H')
    longest = 0.0
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in pep and j in pep:
            longest = max(longest, float(np.linalg.norm(pos[i] - pos[j])))
    omegas = []
    for a, b in zip(residues[:-1], residues[1:]):
        if a['c'] is not None and b['n'] is not None:
            omegas.append(_dihedral(pos[a['ca']], pos[a['c']], pos[b['n']], pos[b['ca']]))
    dev = [180.0 - abs(o) for o in omegas]
    return {'residues': rows,
            'max_ca_drift': max((x['ca_drift'] for x in rows), default=0.0),
            'max_func_drift': max((x['func_drift'] for x in rows if x['func_drift'] is not None),
                                  default=None),
            'n_D': sum(1 for x in rows if x['hand'] == 'D'),
            'n_flat': sum(1 for x in rows if x['hand'] == 'flat'),
            'longest_bond': longest, 'omega': omegas,
            'worst_omega_dev': max(dev, default=0.0),
            'n_twisted': sum(1 for d in dev if d > 30.0)}
