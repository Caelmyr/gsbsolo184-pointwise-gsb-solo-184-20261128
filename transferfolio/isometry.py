"""Planar isometries for a pair of unnumbered guide holes.

The two positioning holes of a transfer card have no left/right identity. A pair
of equal-length hole segments therefore admits four plane isometries mapping the
original pair onto the observed pair as an unordered set: two orientation
preserving (direct) motions and two orientation reversing (mirror) motions. The
input order of the hole points never fixes the correspondence; both pairings are
enumerated for both orientation classes.
"""

from math import cos, degrees, sin
from itertools import permutations

import numpy as np

from .values import InputError, rounded


DIRECT = "direct"
REVERSED = "reflected"
ORIENTATION_CLASSES = (DIRECT, REVERSED)

ARCHIVE_USE = "archive-original"
IMPRINT_USE = "imprint-transfer"
INTENDED_USES = (ARCHIVE_USE, IMPRINT_USE)
USE_LABELS = {
    ARCHIVE_USE: "Archive original: same handedness, turn without turning face down",
    IMPRINT_USE: "Imprint handoff: face-down transfer reverses orientation",
}
# A chosen use admits exactly one orientation class of physical isometry.
USE_CLASSES = {ARCHIVE_USE: DIRECT, IMPRINT_USE: REVERSED}

# Review outcomes: conflict / pending / purpose mismatch / verify only.
OUTCOME_CONFLICT = "conflict"
OUTCOME_PENDING = "pending-evidence"
OUTCOME_MISMATCH = "purpose-mismatch"
OUTCOME_VERIFY = "verify-finding"

_ROUND = 8
_MATRIX_DIGITS = 10


def checked_use(value):
    if not isinstance(value, str) or value not in INTENDED_USES:
        listing = ", ".join(INTENDED_USES)
        raise InputError(f"Saved use must be one of {listing}.")
    return value


def _pair_centered(points):
    pair = np.asarray(points, dtype=np.float64)
    if pair.shape != (2, 2) or np.linalg.norm(pair[0] - pair[1]) < 1e-8:
        raise InputError("The two original holes must be distinct points.")
    return pair, pair.mean(axis=0)


def _signed_angle(vectors_a,vectors_b):
    """Signed angle rotating the vectors of pair a onto those of pair b."""
    cross=float(np.sum(vectors_a[:,0]*vectors_b[:,1]-vectors_a[:,1]*vectors_b[:,0]))
    dot=float(np.sum(vectors_a*vectors_b))
    return float(np.arctan2(cross,dot))


def fit_isometry(original, observed, orientation, pairing):
    """Exact 2-D isometry for one orientation class and one hole pairing.

    ``pairing`` gives, for each observed hole in input order, the original hole
    index it is matched to. The direct class fits a rotation (det +1); the
    reflected class fits a rotation composed with one reflection (det -1).
    """
    original=np.asarray(original,dtype=np.float64)
    observed=np.asarray(observed,dtype=np.float64)
    ref,ref_centre=_pair_centered(original)
    obs,obs_centre=_pair_centered(observed)
    matched_ref=ref[list(pairing)]
    ref_vectors=matched_ref-ref_centre
    obs_vectors=obs-obs_centre
    if orientation==REVERSED:
        # Reflect the observed vectors across the x axis, then rotate the
        # original vectors onto the mirrored target. The composed linear part
        # has determinant -1 and is a genuine plane reflection.
        angle=_signed_angle(ref_vectors,obs_vectors*np.array([1.0,-1.0]))
    else:
        angle=_signed_angle(ref_vectors,obs_vectors)
    rotation=np.array([[cos(angle),-sin(angle)],[sin(angle),cos(angle)]])
    if orientation==REVERSED:
        linear=rotation@np.diag([1.0,-1.0])
    else:
        linear=rotation
    translation=obs_centre-linear@ref_centre
    matrix=np.eye(3)
    matrix[:2,:2]=linear
    matrix[:2,2]=translation
    return matrix,angle


def apply(matrix, points):
    points=np.asarray(points,dtype=np.float64)
    return np.einsum("jk,...k->...j",matrix[:2,:2],points)+matrix[:2,2]


def _rotation_label(angle):
    degrees_value = (degrees(angle) + 360.0) % 360.0
    if abs(degrees_value) < 1e-6 or abs(degrees_value - 360.0) < 1e-6:
        return "identity rotation"
    if abs(degrees_value - 180.0) < 1e-6:
        return "half-turn rotation"
    return f"rotation {rounded(degrees_value, 4)} degrees"


def _mirror_axis_label(angle):
    # The linear part is R(angle) @ diag(1, -1), a reflection whose axis has
    # direction angle / 2.
    axis = ((degrees(angle) / 2.0) + 360.0) % 180.0
    if abs(axis) < 1e-6 or abs(axis - 180.0) < 1e-6:
        return "reflection across a horizontal axis"
    if abs(axis - 90.0) < 1e-6:
        return "reflection across a vertical axis"
    return f"reflection across an axis at {rounded(axis, 4)} degrees"


def candidate_isometries(original_holes, observed_holes=None):
    """All four plane isometries matching the unordered original hole pair.

    Returns direct and reversed candidates for both hole pairings. When no
    observed pair is supplied the original pair is the target, so the archive
    keeps the constraints each physical motion would satisfy on the same grid.
    """
    target = original_holes if observed_holes is None else observed_holes
    candidates = []
    for orientation in ORIENTATION_CLASSES:
        for pairing in permutations(range(2)):
            matrix, angle = fit_isometry(original_holes, target, orientation, pairing)
            identity = f"{orientation}-{'identity' if pairing == (0, 1) else 'swapped'}"
            if orientation == DIRECT:
                description = _rotation_label(angle)
            else:
                description = _mirror_axis_label(angle)
            record = {
                "candidate": identity,
                "orientation_class": orientation,
                "hole_pairing": list(pairing),
                "matrix": np.round(matrix, _MATRIX_DIGITS).tolist(),
                "rotation_degrees": rounded((degrees(angle) + 360.0) % 360.0, 6),
                "description": description,
            }
            if observed_holes is not None:
                projected = apply(matrix, original_holes)
                residuals = np.linalg.norm(projected - np.asarray(target, dtype=np.float64)[list(pairing)], axis=1)
                record["hole_residual_px"] = [rounded(value, _ROUND) for value in residuals]
                record["hole_residual_max_px"] = rounded(float(np.max(residuals)), _ROUND)
            candidates.append(record)
    return candidates


def matrix_of(candidate):
    matrix = np.asarray(candidate["matrix"], dtype=np.float64)
    if matrix.shape != (3, 3) or abs(np.linalg.det(matrix[:2, :2])) < 1 - 1e-6:
        raise InputError("A saved hole isometry is not a rigid plane motion.")
    return matrix


def spacing_match(original_holes, observed_holes, tolerance):
    original_span = float(np.linalg.norm(np.subtract(*original_holes)))
    observed_span = float(np.linalg.norm(np.subtract(*observed_holes)))
    return abs(original_span - observed_span) <= tolerance, rounded(abs(original_span - observed_span), _ROUND)
