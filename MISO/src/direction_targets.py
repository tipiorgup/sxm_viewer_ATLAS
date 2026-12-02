"""
direction_targets.py

Resolve the coordinate targets of `direction` entries before the chain builder
sees them.

A `direction` entry can point a carbon at a fixed point instead of at another
sugar.  The point is written in one of two ways, the same convention that
pipeline.resolve_coordinates already uses for PEtN and lipid targets,
midpoints and connection blobs:

    ['GlcNAc_10', 'C1', [12]]               one number: row 12 of the
                                            coordinates CSV (counted from 0
                                            after the header)
    ['GlcNAc_10', 'C1', [x, y, z]]          three numbers: an explicit point

The coordinate may also come first ([[12], 'GlcNAc_10', 'C1']) or sit in the
acceptor slot of the six element form
([donor, donor_C, [12], None, 'beta', name]).

A CSV row is read as [X (Angstrom), Y (Angstrom), Height], exactly what
pipeline.load_circle_data returns as `circles`; the Z (Angstrom) column is
brightness and is not used here.

Before this module existed, `direction` entries reached the builder
unresolved, and np.array([12]) was broadcast to the point (12, 12, 12).
check_coordinate_target() lets the builder refuse such a target instead.
"""

import numbers

import numpy as np


def _is_number(value):
    """True for int or float values (numpy scalars included), never for bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _is_coordinate(value):
    return isinstance(value, (list, tuple, np.ndarray))


def resolve_target(value, circles, label="target"):
    """
    Turn one coordinate target into a plain [x, y, z] list of floats.

    value   : [row] or [x, y, z]
    circles : (N, 3) array of [X, Y, Height] rows from the coordinates CSV
    label   : name used in error messages, for example 'GlcNAc_10.C1'

    Raises ValueError for anything else, so a bad target stops the run with a
    clear message instead of being broadcast by numpy.
    """
    items = list(value)

    if len(items) == 1:
        row = items[0]
        if not isinstance(row, numbers.Integral) or isinstance(row, (bool, np.bool_)):
            raise ValueError(
                f"direction target for {label}: a one number target must be an "
                f"integer row of the coordinates CSV, got {value!r}")
        row = int(row)
        if circles is None:
            raise ValueError(
                f"direction target for {label}: row {row} given but no "
                f"coordinates CSV was loaded")
        n_rows = len(circles)
        if row < 0 or row >= n_rows:
            raise ValueError(
                f"direction target for {label}: row {row} is outside the "
                f"coordinates CSV, which has {n_rows} rows counted from 0")
        return [float(v) for v in circles[row]]

    if len(items) == 3:
        if not all(_is_number(v) for v in items):
            raise ValueError(
                f"direction target for {label}: [x, y, z] must be three "
                f"numbers, got {value!r}")
        return [float(v) for v in items]

    raise ValueError(
        f"direction target for {label}: expected [row] or [x, y, z], "
        f"got {value!r} ({len(items)} values)")


def resolve_direction_targets(direction_entries, circles, verbose=True):
    """
    Return a copy of the `direction` list with every coordinate target resolved
    to [x, y, z].  Entries between two sugars are returned unchanged.
    """
    if not direction_entries:
        return direction_entries

    resolved = []
    report = []

    for entry in direction_entries:
        entry = list(entry)

        if len(entry) == 3 and _is_coordinate(entry[2]):
            label = f"{entry[0]}.{entry[1]}"
            original = entry[2]
            entry[2] = resolve_target(original, circles, label)
            report.append((label, original, entry[2]))

        elif len(entry) == 3 and _is_coordinate(entry[0]):
            label = f"{entry[1]}.{entry[2]}"
            original = entry[0]
            entry[0] = resolve_target(original, circles, label)
            report.append((label, original, entry[0]))

        elif len(entry) == 6 and _is_coordinate(entry[2]):
            label = f"{entry[0]}.{entry[1]}"
            original = entry[2]
            entry[2] = resolve_target(original, circles, label)
            report.append((label, original, entry[2]))

        resolved.append(entry)

    if verbose and report:
        print("\n" + "=" * 70)
        print("DIRECTION TARGETS")
        print("=" * 70)
        for label, original, xyz in report:
            source = (f"row {int(list(original)[0])}" if len(list(original)) == 1
                      else "explicit")
            print(f"  {label:<22} {source:<10} "
                  f"({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}) A")

    return resolved


def check_coordinate_target(coord, label="target"):
    """
    Guard for the chain builder: a coordinate target must already be [x, y, z].

    A one number target here means the row was never looked up; numpy would
    silently broadcast it to (n, n, n).
    """
    items = list(coord)
    if len(items) != 3 or not all(_is_number(v) for v in items):
        raise ValueError(
            f"coordinate target for {label} must be [x, y, z], got {coord!r}. "
            f"A one number target is a row of the coordinates CSV; resolve it "
            f"with resolve_direction_targets() before building the chain.")


# ---------------------------------------------------------------------------
# Keeping a direction after assembly
# ---------------------------------------------------------------------------
#
# A direction says which way one carbon of a sugar points: from the sugar's
# centre towards the target.  It is held in the surface plane (x, y) only, so
# the sugar can still tilt while REFINE flattens it, and a target height that
# differs from the sugar's height does not tilt the ring.  Sugars without a
# direction are not affected.
#
# Each direction has a free zone: no force while the carbon is within
# free_deg of its target (seen from above), so the sugar can still wobble and
# the bonds can settle.  Beyond it the term pulls the carbon back with a
# torque that rises within about soft_deg to a ceiling and stays there:
#
#     E(angle) = torque * soft * ln cosh((angle - free) / soft)   (angle > free)
#     dE/d angle = torque * tanh((angle - free) / soft)
#
# The angle is measured in the plane only, so tilting the carbon out of the
# plane gains nothing (a term weighted by the in plane length would let the
# sugar stand the carbon up instead of turning it).  The ceiling `torque`
# keeps a direction from tearing a bond open: when a direction and a bond
# disagree, the bond stretches only a little and the direction is the one
# that gives, ends off target and is flagged.
#
# A direction that cannot be met is never a reason to drop a structure: the
# structure is built as close as possible and the direction is flagged when
# it ends more than DIRECTION_FLAG_DEG off.

DIRECTION_FREE_DEG = 15.0
DIRECTION_FLAG_DEG = 20.0
DIRECTION_SCREEN_DEG = 30.0      # face screening only removes faces clearly off
DIRECTION_SOFT_DEG = 3.0         # the torque reaches 76 percent of its ceiling here
DIRECTION_MIN_XY = 0.2           # A; a carbon closer to the axis has no in plane direction
DIRECTION_EPS = 1e-9


def direction_targets(direction_entries):
    """
    The coordinate targets of a resolved `direction` list, one dict per entry:
    {'sugar', 'carbon', 'target' (3 floats), 'name'}.  Entries between two
    sugars are skipped; they are linkages, not directions.
    """
    out = []
    for entry in direction_entries or []:
        entry = list(entry)
        if len(entry) == 3 and _is_coordinate(entry[2]):
            sugar, carbon, target = entry[0], entry[1], entry[2]
        elif len(entry) == 3 and _is_coordinate(entry[0]):
            target, sugar, carbon = entry[0], entry[1], entry[2]
        elif len(entry) == 6 and _is_coordinate(entry[2]):
            sugar, carbon, target = entry[0], entry[1], entry[2]
        else:
            continue
        label = f"{sugar}.{carbon}"
        check_coordinate_target(target, label)
        out.append({'sugar': sugar, 'carbon': carbon,
                    'target': [float(v) for v in target], 'name': label})
    return out


def planar_unit(vector):
    """Unit vector of the (x, y) part of *vector* as a length 3 array with
    z = 0, or None when that part is too short to define a direction."""
    v = np.array([float(vector[0]), float(vector[1]), 0.0])
    n = np.linalg.norm(v)
    if n < DIRECTION_EPS:
        return None
    return v / n


def planar_angle_deg(u, t):
    """Angle in degrees between the (x, y) parts of u and t (180 if either
    is too short to define a direction)."""
    a, b = planar_unit(u), planar_unit(t)
    if a is None or b is None:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def planar_direction_term(u, t_unit, torque, free_deg=DIRECTION_FREE_DEG,
                          soft_deg=DIRECTION_SOFT_DEG):
    """
    Energy and gradient of the direction term with respect to u.

    u        : (3,) vector from the sugar centre to the carbon
    t_unit   : (3,) unit vector in the plane (z = 0) towards the target
    torque   : ceiling of dE/d(angle), energy per radian
    free_deg : free zone; no energy while the in plane angle is below it
    soft_deg : how fast the torque rises past the free zone
    Returns (energy, gradient (3,)); the gradient has no z component.
    """
    uxy = np.array([u[0], u[1], 0.0])
    n = np.linalg.norm(uxy)
    if n < DIRECTION_MIN_XY:
        return 0.0, np.zeros(3)
    u_hat = uxy / n
    c = float(np.clip(u_hat @ t_unit, -1.0, 1.0))
    angle = float(np.arccos(c))
    excess = angle - np.radians(free_deg)
    if excess <= 0.0:
        return 0.0, np.zeros(3)
    soft = np.radians(soft_deg)
    x = excess / soft
    # ln cosh(x) without overflow for large x
    energy = torque * soft * (np.abs(x) + np.log1p(np.exp(-2.0 * np.abs(x))) - np.log(2.0))
    dE_dangle = torque * np.tanh(x)
    sin_a = max(np.sqrt(max(1.0 - c * c, 0.0)), 1e-9)
    dangle_du = (c * u_hat - t_unit) / (n * sin_a)      # in plane, z = 0
    return float(energy), dE_dangle * dangle_du


def validate_directions(directions, molecule_data_dict):
    """
    Check the directions against the sugars that were built.

    Raises ValueError for a sugar that does not exist, a carbon the sugar
    does not have, or the same carbon given two targets.  Returns a list of
    warnings (a sugar whose orientation the user fixed in the GUI CSV keeps
    that orientation; its directions are only reported).
    """
    warnings = []
    seen = set()
    for d in directions:
        sugar, carbon = d['sugar'], d['carbon']
        if sugar not in molecule_data_dict:
            raise ValueError(f"direction {d['name']}: no sugar named {sugar!r}")
        cmap = molecule_data_dict[sugar].get('carbon_map', {})
        if carbon not in cmap or not isinstance(cmap[carbon], (int, np.integer)):
            known = sorted(k for k, v in cmap.items() if isinstance(v, (int, np.integer))
                           and str(k).startswith('C'))
            raise ValueError(f"direction {d['name']}: {sugar} has no carbon {carbon!r} "
                             f"(known: {', '.join(known)})")
        if (sugar, carbon) in seen:
            raise ValueError(f"direction {d['name']}: given more than once")
        seen.add((sugar, carbon))
        if molecule_data_dict[sugar].get('fixed_orientation'):
            warnings.append(f"{d['name']}: {sugar} has a user defined orientation; it keeps "
                            f"that orientation and this direction is only reported")
    return warnings


def direction_angles(chain_dict, directions):
    """{direction name: in plane angle in degrees} for the sugars in chain_dict."""
    out = {}
    for d in directions:
        md = chain_dict.get(d['sugar'])
        if md is None or d['carbon'] not in md.get('carbon_map', {}):
            continue
        com = np.asarray(md['COM'], dtype=float)
        c = np.asarray(md['absolute_coordinates'][md['carbon_map'][d['carbon']]], dtype=float)
        out[d['name']] = planar_angle_deg(c - com, np.asarray(d['target'], dtype=float) - com)
    return out
