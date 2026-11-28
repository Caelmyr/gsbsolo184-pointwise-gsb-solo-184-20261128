"""Contract tests for unordered-hole planar isometries and transfer review.

Run with:
    PYTHONPATH=/opt/pointwise-env/site-packages:. python3 -m unittest tests.test_isometry -v
"""
import unittest

import numpy as np

from transferfolio import isometry
from transferfolio.datum_witness import evaluate_isometries, review_outcome
from transferfolio.frame import Frame, Scene


HEIGHT, WIDTH = 288, 466
HOLES = [[145, 155], [325, 155]]
# Four test sites per role, chosen so every hole isometry maps each role's set
# onto itself, allowing each of the four motions to be uniquely identified.
RED_SITES = [[205, 112], [205, 198], [265, 112], [265, 198]]
BLUE_SITES = [[218, 128], [218, 182], [252, 128], [252, 182]]
TAGS = {"red": RED_SITES, "blue": BLUE_SITES}
GAP, TOLERANCE = 42, 1.0


def _scene():
    return Scene.read(
        {"name": "synth", "captured_at": "2026-11-28T09:00:00+00:00", "orientation": "upright",
         "light_mode": "reflected", "specimen_kind": "transfer-original",
         "specimen_part": "datum-field", "mm_per_pixel": 0.025, "notes": "synthetic"},
        synthetic=True,
    )


def _frame(red_xy, blue_xy, unmeasured=()):
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    rgb = np.full((HEIGHT, WIDTH, 3), [200, 200, 200], np.uint8)
    valid = np.ones((HEIGHT, WIDTH), bool)
    for hx, hy in HOLES:
        rgb[(xx - hx) ** 2 + (yy - hy) ** 2 <= 10] = [30, 30, 30]
    for x, y in red_xy:
        rgb[y - 3:y + 4, x - 3:x + 4] = [206, 56, 54]
    for x, y in blue_xy:
        rgb[y - 3:y + 4, x - 3:x + 4] = [62, 91, 208]
    for x, y in unmeasured:
        valid[y, x] = False
    return Frame(rgb, valid, _scene())


def _candidate_matrix(name):
    return np.asarray(
        next(c for c in isometry.candidate_isometries(HOLES, HOLES) if c["candidate"] == name)["matrix"]
    )


class IsometryGeometryTests(unittest.TestCase):
    def test_four_candidates_cover_both_classes_and_pairings(self):
        candidates = isometry.candidate_isometries(HOLES)
        ids = {c["candidate"] for c in candidates}
        self.assertEqual(
            ids,
            {"direct-identity", "direct-swapped", "reflected-identity", "reflected-swapped"},
        )
        for c in candidates:
            linear = np.asarray(c["matrix"])[:2, :2]
            expected_det = 1.0 if c["orientation_class"] == isometry.DIRECT else -1.0
            self.assertAlmostEqual(np.linalg.det(linear), expected_det, places=9)
            np.testing.assert_allclose(linear @ linear.T, np.eye(2), atol=1e-9)

    def test_input_order_does_not_fix_correspondence(self):
        observed = [[150, 160], [320, 150]]
        forward = isometry.candidate_isometries(HOLES, observed)
        reversed_order = isometry.candidate_isometries(list(reversed(HOLES)), list(reversed(observed)))
        matrices = {c["candidate"]: np.asarray(c["matrix"]) for c in forward}
        for c in reversed_order:
            np.testing.assert_allclose(np.asarray(c["matrix"]), matrices[c["candidate"]], atol=1e-9)

    def test_all_motions_map_the_hole_pair_with_zero_residual(self):
        for c in isometry.candidate_isometries(HOLES, HOLES):
            self.assertEqual(c["hole_residual_max_px"], 0.0)


class ReviewVerdictTests(unittest.TestCase):
    def setUp(self):
        # Original carries one red and one blue mark at distinct general sites.
        self.source = _frame([RED_SITES[0]], [BLUE_SITES[1]])

    def _witness(self, name):
        matrix = _candidate_matrix(name)
        red = np.rint(isometry.apply(matrix, [RED_SITES[0]])).astype(int).tolist()
        blue = np.rint(isometry.apply(matrix, [BLUE_SITES[1]])).astype(int).tolist()
        return _frame(red, blue)

    def _verdict(self, witness, use):
        candidates, absence = evaluate_isometries(HOLES, HOLES, TAGS, self.source, witness, GAP, TOLERANCE, 2)
        outcome, _, _, eligible = review_outcome(candidates, use)
        return outcome, [c["candidate"] for c in eligible], absence

    def test_each_isometry_is_uniquely_identified(self):
        for name in ("direct-identity", "direct-swapped", "reflected-identity", "reflected-swapped"):
            candidates, _ = evaluate_isometries(HOLES, HOLES, TAGS, self.source, self._witness(name), GAP, TOLERANCE, 2)
            eligible = [c["candidate"] for c in candidates if c["eligible"]]
            self.assertEqual(eligible, [name])

    def test_archive_use_verifies_direct_and_rejects_reflected(self):
        direct, direct_ids, _ = self._verdict(self._witness("direct-identity"), isometry.ARCHIVE_USE)
        reflected, reflected_ids, _ = self._verdict(self._witness("reflected-identity"), isometry.ARCHIVE_USE)
        self.assertEqual(direct, isometry.OUTCOME_VERIFY)
        self.assertEqual(direct_ids, ["direct-identity"])
        self.assertEqual(reflected, isometry.OUTCOME_MISMATCH)
        self.assertEqual(reflected_ids, ["reflected-identity"])

    def test_imprint_use_verifies_reflected_and_rejects_direct(self):
        reflected, reflected_ids, _ = self._verdict(self._witness("reflected-swapped"), isometry.IMPRINT_USE)
        direct, direct_ids, _ = self._verdict(self._witness("direct-swapped"), isometry.IMPRINT_USE)
        self.assertEqual(reflected, isometry.OUTCOME_VERIFY)
        self.assertEqual(reflected_ids, ["reflected-swapped"])
        self.assertEqual(direct, isometry.OUTCOME_MISMATCH)
        self.assertEqual(direct_ids, ["direct-swapped"])

    def test_conflict_when_no_motion_explains_the_marks(self):
        witness = _frame([[200, 200]], [[260, 185]])
        outcome, eligible, _ = self._verdict(witness, isometry.ARCHIVE_USE)
        self.assertEqual(outcome, isometry.OUTCOME_CONFLICT)
        self.assertEqual(eligible, [])

    def test_unmeasured_original_site_is_an_absence_not_a_missing_mark(self):
        matrix = _candidate_matrix("direct-identity")
        red = np.rint(isometry.apply(matrix, [RED_SITES[0]])).astype(int).tolist()
        blue = np.rint(isometry.apply(matrix, [BLUE_SITES[1]])).astype(int).tolist()
        witness = _frame(red, blue, unmeasured=[tuple(RED_SITES[2])])
        candidates, absence = evaluate_isometries(HOLES, HOLES, TAGS, self.source, witness, GAP, TOLERANCE, 2)
        outcome, _, _ = review_outcome(candidates, isometry.ARCHIVE_USE)[:3]
        self.assertEqual(outcome, isometry.OUTCOME_VERIFY)
        reasons = [row for row in absence if not row["measured"]]
        self.assertTrue(reasons)
        self.assertIn("unmeasured", reasons[0]["reason"])

    def test_pending_when_both_classes_survive(self):
        # Symmetric witness layout keeps both direct and reflected motions alive.
        symmetric_tags = {
            "red": [[235, 107], [235, 203]],
            "blue": [[208, 155], [262, 155]],
        }
        source = _frame([[235, 107]], [[262, 155]])
        witness = _frame([[235, 203]], [[262, 155]])
        candidates, _ = evaluate_isometries(HOLES, HOLES, symmetric_tags, source, witness, GAP, TOLERANCE, 2)
        outcome, _, _, eligible = review_outcome(candidates, isometry.ARCHIVE_USE)
        classes = {c["orientation_class"] for c in eligible}
        self.assertEqual(outcome, isometry.OUTCOME_PENDING)
        self.assertEqual(classes, set(isometry.ORIENTATION_CLASSES))

    def test_unconfirmed_holes_block_every_candidate(self):
        # Even with matching marks, a witness whose holes are not both read dark
        # cannot make any isometry eligible.
        witness = self._witness("direct-identity")
        candidates, _ = evaluate_isometries(HOLES, HOLES, TAGS, self.source, witness, GAP, TOLERANCE, known_holes=1)
        self.assertTrue(all(c["geometric_hole_fit"] for c in candidates))
        self.assertFalse(any(c["dark_holes_confirmed"] for c in candidates))
        self.assertFalse(any(c["eligible"] for c in candidates))
        outcome, _, _, eligible = review_outcome(candidates, isometry.ARCHIVE_USE)
        self.assertEqual(outcome, isometry.OUTCOME_CONFLICT)
        self.assertEqual(eligible, [])


if __name__ == "__main__":
    unittest.main()
