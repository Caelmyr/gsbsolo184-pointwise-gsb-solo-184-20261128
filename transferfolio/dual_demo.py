"""Procedural dual-scene lenticular lightbox artwork for the strip-film order.

Two small paintings share one registered detector grid.  Their cell fields are
painted with the same nine true-grey camera codes that the work card lists, so
each original cell reads back as a clean 0..8 ink grade.
"""
from datetime import datetime, timezone

import numpy as np

from .colour import linear_to_srgb
from .frame import Frame, Scene

WIDTH, HEIGHT = 464, 300
DUAL_SOURCE = "transferfolio-dual-scene-lightbox-d9-v1"
DUAL_LABEL = "D-9 · Dual-scene lenticular lightbox"

ORIGIN_X, ORIGIN_Y = 72, 66
CELL_W, CELL_H = 40, 28
COLUMNS, ROWS = 8, 6
GREY_CODES = [0.04, 0.145, 0.25, 0.355, 0.46, 0.565, 0.67, 0.775, 0.88]

# Left painting: a graded lantern with a fine dark brush stroke near its centre.
LEFT_GRADES = [
    [1, 2, 3, 4, 4, 3, 2, 1],
    [2, 3, 5, 6, 6, 5, 3, 2],
    [3, 5, 7, 8, 8, 7, 5, 3],
    [3, 5, 7, 0, 8, 7, 5, 3],
    [2, 3, 5, 6, 6, 5, 3, 2],
    [1, 2, 3, 4, 4, 3, 2, 1],
]
# Right painting: the companion scene, with its own fine stroke pattern.
RIGHT_GRADES = [
    [4, 4, 3, 2, 2, 3, 4, 4],
    [3, 6, 6, 5, 5, 6, 6, 3],
    [2, 7, 1, 3, 3, 1, 7, 2],
    [2, 7, 1, 8, 8, 1, 7, 2],
    [3, 6, 6, 5, 5, 6, 6, 3],
    [4, 4, 3, 2, 2, 3, 4, 4],
]


def _paint_cell_field(grade_grid):
    rgb = np.full((HEIGHT, WIDTH, 3), 232, dtype=np.uint8)
    border = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for row in range(ROWS):
        for col in range(COLUMNS):
            left = ORIGIN_X + col * CELL_W
            top = ORIGIN_Y + row * CELL_H
            right, bottom = left + CELL_W, top + CELL_H
            value = GREY_CODES[grade_grid[row][col]]
            tone = int(linear_to_srgb(np.array([[value]]))[0, 0])
            rgb[top:bottom, left:right] = tone
            # A one-pixel protective clear border sits outside every painted cell.
            for x, y in ((left - 1, top), (right, top), (left - 1, bottom - 1), (right, bottom - 1)):
                if 0 <= x < WIDTH and 0 <= y < HEIGHT:
                    rgb[y, x] = 248
                    border[y, x] = True
    return rgb, border


def painting_frame(grade_grid, name, part, scene_side):
    rgb, _ = _paint_cell_field(grade_grid)
    valid = np.ones((HEIGHT, WIDTH), dtype=bool)
    stamp = datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc)
    meta = Scene.read({
        "name": name,
        "captured_at": stamp.isoformat(),
        "orientation": "upright", "light_mode": "transmitted",
        "instrument": "D-9 calibrated lightbox camera",
        "specimen_kind": "transfer-original", "specimen_part": part,
        "mm_per_pixel": 0.02,
        "notes": f"Procedural dual-scene painting; scene_side={scene_side}; true grey codes match the work card.",
    }, synthetic=True)
    return Frame(rgb, valid, meta)


def dual_scene_workcard(detail_cell=None):
    return {
        "origin_x": ORIGIN_X, "origin_y": ORIGIN_Y,
        "cell_width": CELL_W, "cell_height": CELL_H,
        "columns": COLUMNS, "rows": ROWS, "grey_codes": list(GREY_CODES),
        "detail_cell": detail_cell or [3, 3],
    }


def dual_scene_frames():
    return [
        painting_frame(LEFT_GRADES, "D-9 · Left painting (scene L)", "datum-field", "left"),
        painting_frame(RIGHT_GRADES, "D-9 · Right painting (scene R)", "datum-field", "right"),
    ]


def exposed_film_frame(layout, card, *, half_grey=(), missing=()):
    """Render what the worker's camera sees after the chosen film is exposed.

    Dark strips use the black camera code, clear strips the clear code.  Named
    strips can be rendered half-grey or omitted (masked out) to exercise the
    re-inspection path.
    """
    rgb = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    valid = np.ones((HEIGHT, WIDTH), dtype=bool)
    black = int(linear_to_srgb(np.array([[GREY_CODES[0]]]))[0, 0])
    clear = int(linear_to_srgb(np.array([[GREY_CODES[-1]]]))[0, 0])
    midpoint = (GREY_CODES[0] + GREY_CODES[-1]) / 2
    half_tone = int(linear_to_srgb(np.array([[midpoint]]))[0, 0])
    half_grey = {tuple(item) for item in half_grey}
    missing = {tuple(item) for item in missing}
    cursor = 0
    for row in range(card["rows"]):
        for col in range(card["columns"]):
            bits = layout[cursor]
            cursor += 1
            for half in ("U", "V"):
                left = ORIGIN_X + col * CELL_W
                top = ORIGIN_Y + row * CELL_H
                middle = left + CELL_W // 2
                if half == "U":
                    x0, y0, x1, y1 = left, top, middle, top + CELL_H
                else:
                    x0, y0, x1, y1 = middle, top, left + CELL_W, top + CELL_H
                key = (col, row, half)
                if key in missing:
                    valid[y0:y1, x0:x1] = False
                    continue
                dark = bool(bits >> 1) if half == "U" else bool(bits & 1)
                tone = half_tone if key in half_grey else (black if dark else clear)
                rgb[y0:y1, x0:x1] = tone
    stamp = datetime(2026, 11, 29, 15, 0, tzinfo=timezone.utc)
    meta = Scene.read({
        "name": "D-9 · Exposed strip film re-shot",
        "captured_at": stamp.isoformat(),
        "orientation": "upright", "light_mode": "transmitted",
        "instrument": "D-9 calibrated lightbox camera",
        "specimen_kind": "film-reference", "specimen_part": "film-patch",
        "mm_per_pixel": 0.02,
        "notes": "Worker photograph of the exposed black/white strip film.",
    }, synthetic=True)
    return Frame(rgb, valid, meta)
