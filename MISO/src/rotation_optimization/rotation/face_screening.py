"""
face_screening.py: which faces each sugar can present, given the STM layout.

A face state fixes, for every ring, which face points up (+z).  In a
branched glycan most states are geometrically impossible: a sugar with
several linkages has to point C1 at its parent and C3/C4/C6 at its children
with ONE rigid orientation, and seen from above the order of those carbons
around the ring reverses when the sugar is turned over.  At a branch point
only one face usually fits the layout.

screen_faces tests every sugar on its own (a "star" test): over many
orientations that present a given face, is there one where every linkage
carbon of this sugar is within reach of its partner?  Reach of a partner =
distance of the partner's linkage carbon from the partner COM + one ideal
C...C bridge.  It needs only the templates and the COMs, costs milliseconds,
and is a necessary condition: a face it rejects cannot be built.

Measured on a synthetic branched tree of 15 glucose units (C4 chain, C3 and
C6 branches): it fixed the face of 4 sugars and left 2048 of 32768 states.

Directions (a carbon aimed at a point, see src/direction_targets.py) take
part in the same test: a face also needs an orientation where every direction
of the sugar is met within direction_tolerance, seen from above.  One
direction leaves both faces; two or more at an angle usually fix the face,
because the order of the carbons around the ring reverses with it.  For a
sugar with directions the QUEST solution of each face is tested as well, so a
tight combination of constraints is not missed by the random sample.  A sugar
whose directions cannot be met in either face keeps both faces and is marked
'directions conflict': it is still built, as close as possible, and flagged.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

from .rotation_optimization import ring_atom_order, oriented_ring_normal, solve_wahba_quest
from ...direction_targets import DIRECTION_SCREEN_DEG, planar_unit

IDEAL_BRIDGE_CC = 2.44   # C...C across a C-O-C bridge: 1.43 A bonds, 117 degrees


def _linkages_by_sugar(linkages, molecule_data_dict):
    """{sugar: [(own carbon, partner name or None, partner position, partner carbon)]}."""
    out = {}
    for link in linkages:
        donor, dc, acceptor, ac = link[0], link[1], link[2], link[3]
        if donor not in molecule_data_dict:
            continue
        if isinstance(acceptor, str):
            if acceptor not in molecule_data_dict:
                continue
            out.setdefault(donor, []).append((dc, acceptor, None, ac))
            out.setdefault(acceptor, []).append((ac, donor, None, dc))
        else:
            out.setdefault(donor, []).append((dc, None, np.asarray(acceptor, float)[:3], None))
    return out


def _planar_angles(U, t):
    """In plane angles (degrees) between each row of U and the vector t."""
    t2 = np.asarray(t, dtype=float)[:2]
    tn = np.linalg.norm(t2)
    u2 = np.asarray(U, dtype=float)[:, :2]
    un = np.linalg.norm(u2, axis=1)
    cos = (u2 @ t2) / np.maximum(un * tn, 1e-12)
    ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    ang[(un < 1e-9) | (tn < 1e-9)] = 180.0
    return ang


def _quest_candidates(data, links, dirs, molecule_data_dict, n0, com, rel):
    """QUEST rotations that aim every linkage carbon at its partner and every
    direction carbon at its target, for each face (two weights on the face)."""
    obs, ref = [], []
    cmap = data['carbon_map']
    for own, partner, ppos, pc in links:
        if own not in cmap:
            continue
        target = (np.asarray(molecule_data_dict[partner]['COM'], float)
                  if partner is not None else np.asarray(ppos, float))
        v, w = rel[cmap[own]], target - com
        if np.linalg.norm(v) > 1e-9 and np.linalg.norm(w) > 1e-9:
            obs.append(v / np.linalg.norm(v))
            ref.append(w / np.linalg.norm(w))
    for d in dirs:
        v = rel[cmap[d['carbon']]]
        w = planar_unit(np.asarray(d['target'], float) - com)
        if np.linalg.norm(v) > 1e-9 and w is not None:
            obs.append(v / np.linalg.norm(v))
            ref.append(w)
    out = []
    for face in (1, -1):
        for w_face in (1.0, 3.0):
            weights = [1.0] * len(obs) + [w_face]
            Rm = solve_wahba_quest(obs + [n0], ref + [np.array([0.0, 0.0, float(face)])], weights)
            out.append(R.from_matrix(Rm))
    return R.concatenate(out)


def carbon_reach(mol_data, carbon):
    """Distance of a named carbon from the molecule's COM (0 if unknown)."""
    cmap = mol_data.get('carbon_map', {})
    if carbon not in cmap:
        return 0.0
    xyz = np.asarray(mol_data['absolute_coordinates'], dtype=float)
    return float(np.linalg.norm(xyz[cmap[carbon]] - np.asarray(mol_data['COM'], float)))


def screen_faces(molecule_data_dict, linkages, n_samples=4000, min_up=0.3,
                 tolerance=0.3, bridge=IDEAL_BRIDGE_CC, seed=0,
                 directions=None, direction_tolerance=DIRECTION_SCREEN_DEG):
    """
    Faces each sugar can present while reaching all its linkage partners.

    Parameters
    ----------
    linkages : normalised linkages [donor, donor_C, acceptor, acceptor_C, ...]
        (acceptor may be a coordinate).
    min_up : float
        A face counts as presented when n_z * face > min_up (n = oriented
        ring normal), i.e. the ring is tilted less than about 72 degrees.
    tolerance : float (A)
        Slack allowed on top of the reach before a face is rejected.
    directions : list of {'sugar', 'carbon', 'target', 'name'} or None
        Carbons aimed at points (direction_targets.direction_targets).
    direction_tolerance : float (degrees)
        In plane angle within which a direction counts as met here.  Looser
        than the free zone of joint rotation and REFINE, so that the screen
        only removes faces that clearly cannot work.

    Returns
    -------
    dict  {sugar: {'valid': [faces], 'slack': {+1: s, -1: s},
                   'n_linkages': k, 'n_directions': j,
                   'direction_best': {+1: deg, -1: deg}, 'note': str}}
        slack = smallest achievable "worst linkage excess" for that face
        (<= 0 means all linkages reachable at once).  Sugars without a ring
        or without linkages get both faces.  If NEITHER face passes, both are
        kept and note='neither face fits': that points at the layout or the
        linkage hypothesis rather than at the face.
    """
    rots = R.random(n_samples, random_state=seed)
    by_sugar = _linkages_by_sugar(linkages, molecule_data_dict)
    dirs_by_sugar = {}
    for d in directions or []:
        dirs_by_sugar.setdefault(d['sugar'], []).append(d)
    result = {}

    for name, data in molecule_data_dict.items():
        links = by_sugar.get(name, [])
        dirs = [d for d in dirs_by_sugar.get(name, [])
                if d['carbon'] in data.get('carbon_map', {})]
        n0 = oriented_ring_normal(data) if ring_atom_order(data) is not None else None
        if n0 is None or (not links and not dirs):
            result[name] = {'valid': [1, -1], 'slack': {1: 0.0, -1: 0.0},
                            'n_linkages': len(links), 'n_directions': len(dirs),
                            'direction_best': {},
                            'note': 'no ring' if n0 is None else 'no linkage'}
            continue

        com = np.asarray(data['COM'], dtype=float)
        rel = np.asarray(data['absolute_coordinates'], dtype=float) - com
        cand = rots
        if dirs:
            cand = R.concatenate([rots, _quest_candidates(
                data, links, dirs, molecule_data_dict, n0, com, rel)])
        nz = cand.apply(n0)[:, 2]
        slack, direction_best = {}, {}
        for face in (1, -1):
            keep = cand[nz * face > min_up]
            worst = np.full(len(keep), -np.inf)
            for own, partner, ppos, pc in links:
                if own not in data['carbon_map']:
                    continue
                X = keep.apply(rel[data['carbon_map'][own]]) + com
                if partner is not None:
                    target = np.asarray(molecule_data_dict[partner]['COM'], float)
                    allowed = carbon_reach(molecule_data_dict[partner], pc) + bridge
                else:
                    target, allowed = ppos, bridge
                worst = np.maximum(worst, np.linalg.norm(X - target, axis=1) - allowed)
            if not links:
                worst = np.zeros(len(keep))
            ok = np.ones(len(keep), dtype=bool)
            if dirs:
                dir_worst = np.zeros(len(keep))
                for d in dirs:
                    U = keep.apply(rel[data['carbon_map'][d['carbon']]])
                    dir_worst = np.maximum(
                        dir_worst, _planar_angles(U, np.asarray(d['target'], float) - com))
                direction_best[face] = float(dir_worst.min()) if len(keep) else 180.0
                ok = dir_worst <= direction_tolerance
            slack[face] = float(worst[ok].min()) if ok.any() else np.inf

        valid = [f for f in (1, -1) if slack[f] <= tolerance]
        note = ''
        if not valid:
            if dirs and all(direction_best.get(f, 0.0) > direction_tolerance for f in (1, -1)):
                note = 'directions conflict'
            else:
                note = 'neither face fits'
            valid = [1, -1]
        elif len(valid) == 1:
            note = 'face fixed by layout'
        result[name] = {'valid': valid, 'slack': slack, 'n_linkages': len(links),
                        'n_directions': len(dirs), 'direction_best': direction_best,
                        'note': note}
    return result


def count_states(mol_order, allowed):
    """Number of face states allowed by a {sugar: [faces]} map."""
    return int(np.prod([len(allowed.get(m, [1, -1])) for m in mol_order], dtype=object))
