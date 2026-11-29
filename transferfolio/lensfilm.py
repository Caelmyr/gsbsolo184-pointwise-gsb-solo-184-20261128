"""Dual-scene lenticular transfer-film planning and exposed-film rechecks.

The lightbox holds two small paintings side by side.  From the left side a
visitor reads the left painting (scene L); from the right side the right
painting (scene R).  Each original cell of the transfer grid contributes two
micro strips: the left half strip ``U`` and the right half strip ``V``.  A
strip is either exposed dark (1) or left clear (0).

On this calibrated lightbox the ink grade (0..8) seen at cell ``i`` is

    L_i = 5 U_i + 2 V_i + 1 V_(i-1)
    R_i = 4 V_i + 3 U_i + 1 U_(i+1)

Neighbours outside the painted field, blank strips and the protective border
outside the artwork contribute zero.  Every row is planned independently.
"""

from io import BytesIO

import numpy as np
from PIL import Image

from .colour import luminance_from_frame
from .datum_witness import same_grid
from .values import InputError, integer, rounded

MAX_LEVEL = 8
MAX_COLUMNS = 32
MAX_ROWS = 32
STATE_LIMIT = 4096
FRONT_LIMIT = 256
SUPPORT_FLOOR = 0.5
HALF_GREY_TOLERANCE = 0.12
DARK_CODE = 0
CLEAR_CODE = 255

# Calibrated per-strip optical weights on this lightbox.
WEIGHTS = {
    "left": {"u_self": 5, "v_self": 2, "v_left_neighbour": 1},
    "right": {"v_self": 4, "u_self": 3, "u_right_neighbour": 1},
}


def _number(value, label, low, high):
    return integer(value, label, low, high)


def parse_workcard(options):
    """Validate the work card geometry, true grey codes and optical weights."""
    card = options.get("workcard")
    if not isinstance(card, dict):
        raise InputError("Provide the work card with origin, cell size, grid and true grey codes.")
    origin_x = _number(card.get("origin_x"), "Original cell origin x", 0, 1023)
    origin_y = _number(card.get("origin_y"), "Original cell origin y", 0, 1023)
    cell_w = _number(card.get("cell_width"), "Original cell width", 1, 256)
    cell_h = _number(card.get("cell_height", cell_w), "Original cell height", 1, 256)
    columns = _number(card.get("columns"), "Original cell columns", 1, MAX_COLUMNS)
    rows = _number(card.get("rows"), "Original cell rows", 1, MAX_ROWS)
    codes = card.get("grey_codes")
    if not isinstance(codes, list) or len(codes) != MAX_LEVEL + 1:
        raise InputError(f"List the {MAX_LEVEL + 1} true grey camera codes for grades 0..8.")
    levels = []
    for index, code in enumerate(codes):
        levels.append(rounded(float(value_float(code, f"True grey code {index}")), 6))
    if any(levels[index] <= levels[index - 1] for index in range(1, len(levels))):
        raise InputError("True grey codes must rise strictly from grade 0 (blackest) to grade 8 (clearest).")
    if not all(0.0 <= code <= 1.0 for code in levels):
        raise InputError("True grey camera codes must be linear light values between 0 and 1.")
    detail = card.get("detail_cell")
    detail_cell = None
    if detail is not None:
        if not isinstance(detail, list) or len(detail) != 2:
            raise InputError("The teaching detail cell must be [column, row] indices.")
        detail_col = _number(detail[0], "Teaching detail column", 0, columns - 1)
        detail_row = _number(detail[1], "Teaching detail row", 0, rows - 1)
        detail_cell = [detail_col, detail_row]
    weights = parse_weights(card.get("weights"))
    return {
        "origin_x": origin_x, "origin_y": origin_y, "cell_width": cell_w, "cell_height": cell_h,
        "columns": columns, "rows": rows, "grey_codes": levels, "detail_cell": detail_cell,
        "weights": weights,
    }


def value_float(value, label):
    if isinstance(value, bool):
        raise InputError(f"{label} must be numeric.")
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise InputError(f"{label} must be numeric.") from exc
    if not np.isfinite(result):
        raise InputError(f"{label} must be finite.")
    return result


def parse_weights(raw):
    weights = {side: dict(rule) for side, rule in WEIGHTS.items()}
    if raw is not None:
        if not isinstance(raw, dict):
            raise InputError("Lightbox optical weights must be an object.")
        for side, rule in weights.items():
            supplied = raw.get(side)
            if supplied is None:
                continue
            if not isinstance(supplied, dict):
                raise InputError(f"Optical weights for the {side} scene must be an object.")
            for key in rule:
                if key in supplied:
                    rule[key] = _number(supplied[key], f"{side} {key} weight", 0, MAX_LEVEL)
    for side, rule in weights.items():
        if sum(rule.values()) > MAX_LEVEL:
            raise InputError(f"The {side}-scene optical weights cannot exceed grade {MAX_LEVEL}.")
    return weights


def cell_bounds(card, col, row):
    left = card["origin_x"] + col * card["cell_width"]
    top = card["origin_y"] + row * card["cell_height"]
    return left, top, left + card["cell_width"], top + card["cell_height"]


def strip_bounds(card, col, row, half):
    left, top, right, bottom = cell_bounds(card, col, row)
    middle = left + card["cell_width"] // 2
    if half == "U":
        return left, top, middle, bottom
    return middle, top, right, bottom


def within_frame(card, frame):
    height, width = frame.shape
    left, top, right, bottom = cell_bounds(card, card["columns"] - 1, card["rows"] - 1)
    if left < 0 or top < 0 or right > width or bottom > height:
        raise InputError("The work card cell field extends outside the detector photo.")


def read_grade_grid(frame, card):
    """Read each original painting cell as a 0..8 grade via the true grey codes."""
    within_frame(card, frame)
    light, valid = luminance_from_frame(frame)
    codes = np.asarray(card["grey_codes"], dtype=float)
    grades = np.zeros((card["rows"], card["columns"]), dtype=np.int32)
    unsupported = []
    for row in range(card["rows"]):
        for col in range(card["columns"]):
            left, top, right, bottom = cell_bounds(card, col, row)
            region = light[top:bottom, left:right]
            support = valid[top:bottom, left:right]
            observed = region[support]
            if observed.size < max(1, int(np.ceil(support.size * SUPPORT_FLOOR))):
                unsupported.append({"cell": [col, row], "bounds_xyxy": [left, top, right, bottom],
                                    "supported_pixels": int(observed.size), "required_pixels":
                                    int(np.ceil(support.size * SUPPORT_FLOOR))})
                continue
            median_light = float(np.median(observed))
            grades[row, col] = int(np.argmin(np.abs(codes - median_light)))
    if unsupported:
        positions = ", ".join(f"[c{item['cell'][0]},r{item['cell'][1]}]" for item in unsupported[:8])
        extra = " …" if len(unsupported) > 8 else ""
        raise InputError(
            f"The original painting has {len(unsupported)} cell(s) without enough measured pixels "
            f"to read a 0..8 grade. Re-inspect: {positions}{extra}"
        )
    return grades


def scene_levels(layout, targets, weights):
    """Compute the grades both visitors read for one cell row."""
    columns = len(targets[0])
    u_bits = np.asarray([layout[index] >> 1 for index in range(columns)], dtype=np.int32)
    v_bits = np.asarray([layout[index] & 1 for index in range(columns)], dtype=np.int32)
    v_left = np.concatenate(([0], v_bits[:-1]))
    u_right = np.concatenate((u_bits[1:], [0]))
    left_rule, right_rule = weights["left"], weights["right"]
    seen_left = (left_rule["u_self"] * u_bits + left_rule["v_self"] * v_bits
                 + left_rule["v_left_neighbour"] * v_left)
    seen_right = (right_rule["v_self"] * v_bits + right_rule["u_self"] * u_bits
                  + right_rule["u_right_neighbour"] * u_right)
    return seen_left.clip(0, MAX_LEVEL), seen_right.clip(0, MAX_LEVEL)


def _prune(states):
    """Pareto-prune row states sharing the same carried future variables.

    ``prev_v`` drives the next cell's left-scene neighbour term, while the open
    right-scene self account (and its target) is closed by the next cell's U.
    States with a different carried triple face different futures, so dominance
    is applied only inside an identical group.
    """
    kept = []
    keys = {
        (state["prev_v"], state["open_r_self"], state["open_r_target"], state["has_open"])
        for state in states
    }
    for prev_v, open_r_self, open_r_target, has_open in sorted(keys):
        group = [
            state for state in states
            if state["prev_v"] == prev_v and state["open_r_self"] == open_r_self
            and state["open_r_target"] == open_r_target and state["has_open"] == has_open
        ]
        ordered = sorted(group, key=lambda item: (item["eL"], item["eR"], item["black"], item["mask"]))
        best_right = None
        for state in ordered:
            if best_right is not None and state["eR"] >= best_right:
                continue
            kept.append(state)
            best_right = state["eR"]
    kept.sort(key=lambda item: (
        item["eL"], item["eR"], item["prev_v"], item["has_open"],
        item["open_r_self"], item["open_r_target"], item["mask"]))
    if len(kept) >= STATE_LIMIT:
        raise InputError("The transfer row has too many competing strip layouts; narrow the cell field.")
    return kept


def plan_row(target_left, target_right, weights):
    """Dynamic program over strip cells with the cross-cell neighbour booked late.

    Left scene of cell ``i`` reads ``V_(i-1)``, known when cell ``i`` is added,
    so its full cost is booked immediately.  Right scene of cell ``i`` reads
    ``U_(i+1)``, which only exists once cell ``i+1`` is chosen; the self part of
    ``R_i`` is stored in the state and its neighbour term is added one step
    later.  The final cell has no right neighbour, so it closes at full self.
    """
    columns = len(target_left)
    left_rule, right_rule = weights["left"], weights["right"]
    frontier = [{
        "eL": 0, "eR": 0, "black": 0, "mask": 0,
        "prev_v": 0, "open_r_self": 0, "open_r_target": 0, "has_open": False, "trace": [],
    }]
    for col in range(columns):
        moved = []
        is_last = col + 1 == columns
        for state in frontier:
            for bits in range(4):
                u_bit, v_bit = bits >> 1, bits & 1
                seen_left = min(
                    left_rule["u_self"] * u_bit + left_rule["v_self"] * v_bit
                    + left_rule["v_left_neighbour"] * state["prev_v"], MAX_LEVEL)
                r_self = (right_rule["v_self"] * v_bit + right_rule["u_self"] * u_bit)
                error_left = abs(seen_left - int(target_left[col]))
                error_right = 0
                # Close the previous cell's right-scene account using this U; clip once on the sum.
                if state["has_open"]:
                    closed_r = min(state["open_r_self"]
                                   + right_rule["u_right_neighbour"] * u_bit, MAX_LEVEL)
                    error_right = abs(closed_r - state["open_r_target"])
                if is_last:
                    # Last cell: no U_(i+1), its right scene is pure self.
                    error_right += abs(min(r_self, MAX_LEVEL) - int(target_right[col]))
                    open_r_self, open_r_target, has_open = 0, 0, False
                    # Terminal states have no future cell, so no carried variables.
                    prev_v_out = 0
                else:
                    open_r_self, open_r_target = r_self, int(target_right[col])
                    has_open, prev_v_out = True, v_bit
                moved.append({
                    "eL": state["eL"] + error_left,
                    "eR": state["eR"] + error_right,
                    "black": state["black"] + u_bit + v_bit,
                    "mask": (state["mask"] << 2) | bits,
                    "prev_v": prev_v_out, "open_r_self": open_r_self,
                    "open_r_target": open_r_target, "has_open": has_open,
                    "trace": state["trace"] + [bits],
                })
        frontier = _prune(moved)
    return [(state["eL"], state["eR"], state["black"], state["mask"], state["trace"]) for state in frontier]


def _global_prune(entries):
    ordered = sorted(entries, key=lambda item: (item["eL"], item["eR"], item["black"], item["key"]))
    kept = []
    best_right = None
    for entry in ordered:
        if best_right is not None and entry["eR"] >= best_right:
            continue
        kept.append(entry)
        best_right = entry["eR"]
        if len(kept) > FRONT_LIMIT:
            raise InputError("The dual-scene trade-off front is larger than the supported ledger size.")
    return kept


def combine_rows(row_fronts):
    """Pareto-combine independent cell rows into whole-film trade-off entries."""
    combined = [{"eL": 0, "eR": 0, "black": 0, "key": (), "rows": []}]
    for row_index, front in enumerate(row_fronts):
        merged = []
        for total in combined:
            for state_index, (e_left, e_right, black, mask, trace) in enumerate(front):
                merged.append({
                    "eL": total["eL"] + e_left,
                    "eR": total["eR"] + e_right,
                    "black": total["black"] + black,
                    "key": total["key"] + (mask,),
                    "rows": total["rows"] + [{"row": row_index, "state": state_index, "bits": trace}],
                })
        combined = _global_prune(merged)
    return combined


def layout_from_entry(entry):
    return [bits for row in entry["rows"] for bits in row["bits"]]


def film_views(layout_flat, card):
    """Grade grids that the left and right visitor actually read for a film."""
    columns, rows = card["columns"], card["rows"]
    weights = card["weights"]
    left_view = np.zeros((rows, columns), dtype=np.int32)
    right_view = np.zeros((rows, columns), dtype=np.int32)
    for row in range(rows):
        start = row * columns
        row_layout = layout_flat[start:start + columns]
        seen_left, seen_right = scene_levels(row_layout, (np.zeros(columns), np.zeros(columns)), weights)
        left_view[row] = seen_left
        right_view[row] = seen_right
    return left_view, right_view


def total_errors(layout_flat, left_targets, right_targets, card):
    left_view, right_view = film_views(layout_flat, card)
    return (int(np.abs(left_view - left_targets).sum()),
            int(np.abs(right_view - right_targets).sum()), left_view, right_view)


def choose_candidates(front, left_targets, right_targets, card, detail_col, detail_row):
    """Named, reproducible films spanning the jointly unimprovable front."""
    records = []
    detail_index = detail_row * card["columns"] + detail_col
    for entry in front:
        layout = layout_from_entry(entry)
        e_left, e_right, left_view, right_view = total_errors(layout, left_targets, right_targets, card)
        records.append({"entry": entry, "layout": layout, "eL": e_left, "eR": e_right,
                        "left_view": left_view, "right_view": right_view, "black": entry["black"],
                        "detail_bits": layout[detail_index]})

    def take(predicate, label, secondary):
        chosen = min((item for item in records if predicate(item)),
                     key=lambda item: (secondary(item), item["black"], item["entry"]["key"]))
        chosen["name"] = label
        return chosen

    left_best = take(lambda item: True, "left-best", lambda item: (item["eL"], item["eR"]))
    right_best = take(lambda item: True, "right-best", lambda item: (item["eR"], item["eL"]))
    balanced = take(
        lambda item: True, "balanced-pick",
        lambda item: (item["eL"] + item["eR"], abs(item["eL"] - item["eR"]), item["eL"], item["eR"]),
    )
    different_strip = [item for item in records
                       if item["entry"]["key"] != balanced["entry"]["key"]
                       and item["detail_bits"] != balanced["detail_bits"]]
    if different_strip:
        # Prefer a front film that changes the actual U/V at the teaching cell,
        # while keeping the combined error close to the balanced pick.
        knee = take(
            lambda item: item in different_strip, "knee-alternative",
            lambda item: (item["eL"] + item["eR"], abs(item["eL"] - item["eR"]), item["eL"], item["eR"]),
        )
    elif len(records) > 1:
        knee = take(
            lambda item: item["entry"]["key"] != balanced["entry"]["key"], "knee-alternative",
            lambda item: (item["eL"] + item["eR"], abs(item["eL"] - item["eR"]), item["eL"], item["eR"]),
        )
    else:
        knee = dict(balanced)
        knee["name"] = "knee-alternative"
    return left_best, right_best, balanced, knee


def trade_table(front):
    """Pareto trade points: what each extra grade of left budget buys on the right."""
    if not front:
        return []
    ordered = sorted(front, key=lambda item: (item["eL"], item["eR"]))
    table = []
    previous = None
    for entry in ordered:
        if previous is not None and entry["eL"] == previous["left_budget"]:
            continue
        row = {
            "left_budget": entry["eL"], "achievable": True,
            "left_total_error": entry["eL"], "right_total_error": entry["eR"],
            "dark_strips": entry["black"],
        }
        if previous is not None:
            extra_left = entry["eL"] - previous["left_budget"]
            right_gain = previous["right_total_error"] - entry["eR"]
            row["extra_left_grades"] = extra_left
            row["right_grades_recovered"] = right_gain
            row["right_gain_per_left_grade"] = rounded(right_gain / extra_left, 4)
        table.append(row)
        previous = row
    return table


def choose_detail(card, left_targets, right_targets):
    if card["detail_cell"] is not None:
        return tuple(card["detail_cell"])
    contrast = np.abs(left_targets.astype(int) - right_targets.astype(int))
    row, col = np.unravel_index(np.argmax(contrast), contrast.shape)
    return int(col), int(row)


def detail_report(chosen, alternative, card, left_targets, right_targets, detail_col, detail_row):
    """Teaching note comparing the selected film with another printable film."""
    index = detail_row * card["columns"] + detail_col
    cell_left, cell_top, cell_right, cell_bottom = cell_bounds(card, detail_col, detail_row)
    u_bounds = strip_bounds(card, detail_col, detail_row, "U")
    v_bounds = strip_bounds(card, detail_col, detail_row, "V")

    def snapshot(film):
        layout = film["layout"]
        return {
            "film": film["name"],
            "u_dark": bool(layout[index] >> 1), "v_dark": bool(layout[index] & 1),
            "left_grade": int(film["left_view"][detail_row, detail_col]),
            "right_grade": int(film["right_view"][detail_row, detail_col]),
            "left_grade_error": abs(int(film["left_view"][detail_row, detail_col])
                                    - int(left_targets[detail_row, detail_col])),
            "right_grade_error": abs(int(film["right_view"][detail_row, detail_col])
                                     - int(right_targets[detail_row, detail_col])),
        }

    original_left = int(left_targets[detail_row, detail_col])
    original_right = int(right_targets[detail_row, detail_col])
    painting = card.get("detail_painting")
    if painting not in ("left", "right"):
        painting = "left" if original_left <= original_right else "right"
    selected_snap = snapshot(chosen)
    alternative_snap = snapshot(alternative)
    selected_wins_left = selected_snap["left_grade_error"] <= alternative_snap["left_grade_error"]
    selected_wins_right = selected_snap["right_grade_error"] <= alternative_snap["right_grade_error"]
    closer_view = "left" if selected_wins_left and not selected_wins_right else (
        "right" if selected_wins_right and not selected_wins_left else "both")
    conceded = "right" if closer_view == "left" else ("left" if closer_view == "right" else "none")
    narrative = (
        f"{painting} painting cell [{detail_col}, {detail_row}] holds original grades "
        f"L={original_left}, R={original_right}. The {chosen['name']} exposes "
        f"U={'black' if selected_snap['u_dark'] else 'clear'}, V={'black' if selected_snap['v_dark'] else 'clear'} "
        f"and reads L grade {selected_snap['left_grade']} (off {selected_snap['left_grade_error']}), "
        f"R grade {selected_snap['right_grade']} (off {selected_snap['right_grade_error']}). "
        f"The {alternative['name']} instead uses U={'black' if alternative_snap['u_dark'] else 'clear'}, "
        f"V={'black' if alternative_snap['v_dark'] else 'clear'} "
        f"(L off {alternative_snap['left_grade_error']}, R off {alternative_snap['right_grade_error']})."
    )
    return {
        "painting": painting,
        "cell": [detail_col, detail_row],
        "cell_bounds_xyxy": [cell_left, cell_top, cell_right, cell_bottom],
        "u_strip_bounds_xyxy": list(u_bounds), "v_strip_bounds_xyxy": list(v_bounds),
        "left_original_grade": original_left,
        "right_original_grade": original_right,
        "selected": selected_snap, "alternative": alternative_snap,
        "selected_closer_on": closer_view, "conceded_view": conceded,
        "narrative": narrative,
    }


def expand_strip_planes(layout_flat, card, frame_shape):
    u_plane = np.zeros(frame_shape, dtype=bool)
    v_plane = np.zeros(frame_shape, dtype=bool)
    film_plane = np.zeros(frame_shape, dtype=np.int32)
    cursor = 0
    for row in range(card["rows"]):
        for col in range(card["columns"]):
            bits = layout_flat[cursor]
            cursor += 1
            for half, plane in (("U", u_plane), ("V", v_plane)):
                left, top, right, bottom = strip_bounds(card, col, row, half)
                dark = bool(bits >> 1) if half == "U" else bool(bits & 1)
                if dark:
                    plane[top:bottom, left:right] = True
                    film_plane[top:bottom, left:right] = 1
    return u_plane, v_plane, film_plane


def level_to_grey(grade_grid, card, frame_shape):
    image = np.full(frame_shape, np.nan, dtype=np.float32)
    codes = card["grey_codes"]
    for row in range(card["rows"]):
        for col in range(card["columns"]):
            left, top, right, bottom = cell_bounds(card, col, row)
            image[top:bottom, left:right] = codes[int(grade_grid[row, col])]
    return image


def level_plane(grade_grid, card, frame_shape):
    plane = np.zeros(frame_shape, dtype=np.int32)
    for row in range(card["rows"]):
        for col in range(card["columns"]):
            left, top, right, bottom = cell_bounds(card, col, row)
            plane[top:bottom, left:right] = int(grade_grid[row, col])
    return plane


def film_png(plane):
    """Pure black-and-white strip film: dark ink 0, clear stock 255."""
    rgb = np.where(plane.astype(bool), DARK_CODE, CLEAR_CODE).astype(np.uint8)
    return png_encode(np.repeat(rgb[..., None], 3, axis=2))


def linear_to_display(plane):
    values = np.nan_to_num(np.asarray(plane, dtype=float), nan=1.0)
    rgb = np.rint(values * 255).clip(0, 255).astype(np.uint8)
    return np.repeat(rgb[..., None], 3, axis=2)


def png_encode(rgb):
    output = BytesIO()
    Image.fromarray(rgb).save(output, format="PNG", optimize=False)
    return output.getvalue()


def strip_csv(layout_flat, card):
    from io import StringIO
    writer = StringIO(newline="")
    writer.write("row,cell,u_dark,v_dark,u_bounds_xyxy,v_bounds_xyxy\n")
    cursor = 0
    for row in range(card["rows"]):
        for col in range(card["columns"]):
            bits = layout_flat[cursor]
            cursor += 1
            writer.write(",".join([
                str(row), str(col), str(int(bits >> 1)), str(int(bits & 1)),
                "\"%s\"" % list(strip_bounds(card, col, row, "U")),
                "\"%s\"" % list(strip_bounds(card, col, row, "V")),
            ]) + "\n")
    return writer.getvalue().encode("utf-8-sig")


def _scene_side(frame):
    notes = (frame.metadata.notes or "").lower()
    if "scene_side=left" in notes or "scene l" in notes:
        return "left"
    if "scene_side=right" in notes or "scene r" in notes:
        return "right"
    return None


def ordered_scene_frames(frames, options):
    """Return (left_frame, right_frame) regardless of capture list ordering."""
    sides = options.get("scene_sides")
    if sides is not None:
        if not isinstance(sides, list) or len(sides) != 2 or any(side not in ("left", "right") for side in sides):
            raise InputError("scene_sides must list the left and right painting for the two captures.")
        if len(set(sides)) != 2:
            raise InputError("Name one left and one right painting capture.")
        return frames[sides.index("left")], frames[sides.index("right")]
    detected = [_scene_side(frame) for frame in frames]
    if set(detected) == {"left", "right"}:
        return frames[detected.index("left")], frames[detected.index("right")]
    if any(detected):
        raise InputError("Mark both painting captures with their scene side, or pass scene_sides explicitly.")
    return frames[0], frames[1]


def plan_dual_film(left_frame, right_frame, options):
    left_frame, right_frame = ordered_scene_frames([left_frame, right_frame], options)
    card = parse_workcard(options)
    same_grid(left_frame, right_frame)
    within_frame(card, left_frame)
    left_targets = read_grade_grid(left_frame, card)
    right_targets = read_grade_grid(right_frame, card)
    row_fronts = [
        plan_row(left_targets[row], right_targets[row], card["weights"])
        for row in range(card["rows"])
    ]
    front = combine_rows(row_fronts)
    detail_col, detail_row = choose_detail(card, left_targets, right_targets)
    card["detail_cell"] = [detail_col, detail_row]
    left_best, right_best, balanced, knee = choose_candidates(
        front, left_targets, right_targets, card, detail_col, detail_row
    )
    chosen = balanced
    detail = detail_report(chosen, knee, card, left_targets, right_targets, detail_col, detail_row)
    candidates = []
    for film in (left_best, right_best, balanced, knee):
        candidates.append({
            "name": film["name"], "left_total_error": film["eL"], "right_total_error": film["eR"],
            "dark_strips": int(film["black"]),
            "layout": [int(bits) for bits in film["layout"]],
        })
    u_plane, v_plane, film_plane = expand_strip_planes(chosen["layout"], card, left_frame.shape)
    support = np.zeros(left_frame.shape, dtype=bool)
    left, top, right, bottom = cell_bounds(card, card["columns"] - 1, card["rows"] - 1)
    support[card["origin_y"]:bottom, card["origin_x"]:right] = True
    left_view_image = level_to_grey(chosen["left_view"], card, left_frame.shape)
    right_view_image = level_to_grey(chosen["right_view"], card, left_frame.shape)
    target_left_image = level_to_grey(left_targets, card, left_frame.shape)
    target_right_image = level_to_grey(right_targets, card, left_frame.shape)
    cell_rows = cell_differences(chosen, left_targets, right_targets, card)
    report = {
        "title": "Transfer film ledger · dual-scene strip order",
        "statistics": {
            "cell_rows": card["rows"], "cell_columns": card["columns"],
            "selected_left_total_error": chosen["eL"], "selected_right_total_error": chosen["eR"],
            "minimum_left_total_error": left_best["eL"], "minimum_right_total_error": right_best["eR"],
            "pareto_films": len(front), "selected_dark_strips": int(chosen["black"]),
        },
        "workcard": public_workcard(card),
        "candidates": candidates,
        "trade_off": trade_table(front),
        "cell_differences": cell_rows,
        "teaching_detail": detail,
        "guidance": {
            "workcard": public_workcard(card),
            "selected_film": chosen["name"],
            "layout": [int(bits) for bits in chosen["layout"]],
            "left_total_error": chosen["eL"], "right_total_error": chosen["eR"],
            "left_targets": left_targets.astype(int).tolist(),
            "right_targets": right_targets.astype(int).tolist(),
            "detail_cell": [detail_col, detail_row],
            "detail_left_grade_error": detail["selected"]["left_grade_error"],
            "detail_right_grade_error": detail["selected"]["right_grade_error"],
            "grid": list(left_frame.shape), "orientation": left_frame.metadata.orientation,
            "scale_mm": left_frame.metadata.mm_per_pixel,
        },
        "legend": "Binary U/V strip film. Neighbour strip bleed is included; each cell row is planned anew.",
    }
    arrays = {
        "main": film_plane.astype(np.float32), "support": support,
        "u_strip": u_plane, "v_strip": v_plane, "film": film_plane,
        "left_view": level_plane(chosen["left_view"], card, left_frame.shape),
        "right_view": level_plane(chosen["right_view"], card, left_frame.shape),
        "left_target": level_plane(left_targets, card, left_frame.shape),
        "right_target": level_plane(right_targets, card, left_frame.shape),
        "left_grey": left_view_image, "right_grey": right_view_image,
        "left_target_grey": target_left_image, "right_target_grey": target_right_image,
    }
    return report, arrays


def public_workcard(card):
    return {
        "origin_x": card["origin_x"], "origin_y": card["origin_y"],
        "cell_width": card["cell_width"], "cell_height": card["cell_height"],
        "columns": card["columns"], "rows": card["rows"],
        "grey_codes": card["grey_codes"], "detail_cell": card["detail_cell"],
        "weights": card["weights"],
    }


def cell_differences(film, left_targets, right_targets, card):
    rows = []
    for row in range(card["rows"]):
        for col in range(card["columns"]):
            index = row * card["columns"] + col
            bits = film["layout"][index]
            rows.append({
                "row": row, "cell": col,
                "u_dark": int(bits >> 1), "v_dark": int(bits & 1),
                "left_original": int(left_targets[row, col]),
                "right_original": int(right_targets[row, col]),
                "left_seen": int(film["left_view"][row, col]),
                "right_seen": int(film["right_view"][row, col]),
                "left_abs_error": abs(int(film["left_view"][row, col]) - int(left_targets[row, col])),
                "right_abs_error": abs(int(film["right_view"][row, col]) - int(right_targets[row, col])),
            })
    return rows


def read_exposed_strip(frame, card, col, row, half, black_code, clear_code, tolerance):
    left, top, right, bottom = strip_bounds(card, col, row, half)
    light, valid = luminance_from_frame(frame)
    support = valid[top:bottom, left:right]
    observed = light[top:bottom, left:right][support]
    midpoint = (black_code + clear_code) / 2.0
    if observed.size < max(1, int(np.ceil(support.size * SUPPORT_FLOOR))):
        return {
            "half": half, "cell": [col, row], "bounds_xyxy": [left, top, right, bottom],
            "status": "missing", "supported_pixels": int(observed.size),
            "required_pixels": int(np.ceil(support.size * SUPPORT_FLOOR)),
            "median_light": None, "dark": 0,
        }
    median_light = float(np.median(observed))
    half_grey = abs(median_light - midpoint) <= tolerance * abs(clear_code - black_code)
    # A half-grey strip cannot be proven black or clear, so it is never booked as ink.
    dark = 0 if half_grey else int(median_light < midpoint)
    return {
        "half": half, "cell": [col, row], "bounds_xyxy": [left, top, right, bottom],
        "status": "half-grey" if half_grey else ("dark" if dark else "clear"),
        "supported_pixels": int(observed.size),
        "median_light": rounded(median_light, 6), "dark": dark,
    }


def verify_exposed_film(frame, options):
    guide = options.get("film_plan")
    if not isinstance(guide, dict) or "workcard" not in guide:
        raise InputError("Choose the saved Transfer film ledger order to recheck.")
    card = parse_workcard({"workcard": guide["workcard"]})
    if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Use the exposed film photo on the original registered detector grid.")
    within_frame(card, frame)
    black_code = value_float(options.get("black_code", card["grey_codes"][0]), "Photographed black code")
    clear_code = value_float(options.get("clear_code", card["grey_codes"][-1]), "Photographed clear code")
    if not black_code < clear_code:
        raise InputError("The photographed black code must be darker than the clear code.")
    tolerance = value_float(options.get("half_grey_tolerance", HALF_GREY_TOLERANCE), "Half-grey tolerance")
    if not 0.0 < tolerance < 0.5:
        raise InputError("Half-grey tolerance must lie between 0 and 0.5.")
    anchor = options.get("first_strip")
    if anchor is not None:
        if not isinstance(anchor, list) or len(anchor) != 2:
            raise InputError("The first micro strip position must be [x, y].")
        anchor_x = _number(anchor[0], "First micro strip x", 0, frame.shape[1] - 1)
        anchor_y = _number(anchor[1], "First micro strip y", 0, frame.shape[0] - 1)
        expected_x = card["origin_x"]
        expected_y = card["origin_y"]
        if (anchor_x, anchor_y) != (expected_x, expected_y):
            raise InputError(
                f"The first micro strip must stay registered at [{expected_x}, {expected_y}]; "
                f"the photo gives [{anchor_x}, {anchor_y}]."
            )
    readings = []
    layout = []
    actual_plane = np.zeros(frame.shape, dtype=np.int32)
    read_support = np.zeros(frame.shape, dtype=bool)
    recheck = []
    half_grey = []
    for row in range(card["rows"]):
        for col in range(card["columns"]):
            bits = 0
            for half in ("U", "V"):
                reading = read_exposed_strip(frame, card, col, row, half, black_code, clear_code, tolerance)
                readings.append(reading)
                left, top, right, bottom = reading["bounds_xyxy"]
                if reading["status"] == "missing":
                    recheck.append(reading)
                    continue
                read_support[top:bottom, left:right] = True
                if reading["status"] == "half-grey":
                    half_grey.append(reading)
                if reading["dark"]:
                    actual_plane[top:bottom, left:right] = 1
                    if half == "U":
                        bits |= 2
                    else:
                        bits |= 1
            layout.append(bits)
    left_view, right_view = film_views(layout, card)
    left_targets = np.asarray(guide.get("left_targets", np.zeros((card["rows"], card["columns"]))), dtype=np.int32)
    right_targets = np.asarray(guide.get("right_targets", np.zeros((card["rows"], card["columns"]))), dtype=np.int32)
    if left_targets.shape != (card["rows"], card["columns"]) or right_targets.shape != left_targets.shape:
        raise InputError("The saved order does not carry both original painting grade grids.")
    e_left = int(np.abs(left_view - left_targets).sum())
    e_right = int(np.abs(right_view - right_targets).sum())
    saved_left = int(guide["left_total_error"])
    saved_right = int(guide["right_total_error"])
    detail_col, detail_row = guide["detail_cell"]
    detail_left_error = abs(int(left_view[detail_row, detail_col]) - int(left_targets[detail_row, detail_col]))
    detail_right_error = abs(int(right_view[detail_row, detail_col]) - int(right_targets[detail_row, detail_col]))
    saved_detail_left = int(guide["detail_left_grade_error"])
    saved_detail_right = int(guide["detail_right_grade_error"])
    blockers = [
        f"Re-inspect {len(recheck)} missing micro strip(s) at the listed original positions."
    ] if recheck else []
    if half_grey:
        blockers.append(f"Re-inspect {len(half_grey)} half-grey micro strip(s); they cannot be proven black or clear.")
    detail = {
        "cell": [detail_col, detail_row],
        "left_original_grade": int(left_targets[detail_row, detail_col]),
        "right_original_grade": int(right_targets[detail_row, detail_col]),
        "left_seen_grade": int(left_view[detail_row, detail_col]),
        "right_seen_grade": int(right_view[detail_row, detail_col]),
        "left_grade_error": detail_left_error, "right_grade_error": detail_right_error,
        "saved_left_grade_error": saved_detail_left, "saved_right_grade_error": saved_detail_right,
    }
    verified = (
        not blockers
        and e_left <= saved_left and e_right <= saved_right
        and detail_left_error <= saved_detail_left and detail_right_error <= saved_detail_right
    )
    support = np.zeros(frame.shape, dtype=bool)
    left, top, right, bottom = cell_bounds(card, card["columns"] - 1, card["rows"] - 1)
    support[card["origin_y"]:bottom, card["origin_x"]:right] = True
    left_grey = level_to_grey(left_view, card, frame.shape)
    right_grey = level_to_grey(right_view, card, frame.shape)
    report = {
        "title": "Transfer film repeat · exposed film verification",
        "statistics": {
            "left_total_error": e_left, "right_total_error": e_right,
            "saved_left_total_error": saved_left, "saved_right_total_error": saved_right,
            "detail_left_grade_error": detail_left_error, "detail_right_grade_error": detail_right_error,
            "missing_strips": len(recheck), "half_grey_strips": len(half_grey),
            "verified": bool(verified),
        },
        "workcard": public_workcard(card),
        "teaching_detail": detail,
        "strip_readings": readings,
        "recheck_positions": recheck + half_grey,
        "decision": {
            "usable": not blockers,
            "verified": bool(verified),
            "reason": "All micro strips read black or clear and both scenes stay within the saved order."
            if verified else
            ("Re-inspect the flagged original strip positions before this film can be verified."
             if blockers else "The re-shot film is fully readable but its scene errors exceed the saved order."),
        },
        "legend": "Recomputes both scenes from the actual exposed black/clear strips; original grid and border are untouched.",
    }
    arrays = {
        "main": actual_plane.astype(np.float32), "support": support,
        "actual_strip": actual_plane, "read_mask": read_support,
        "left_view": level_plane(left_view, card, frame.shape),
        "right_view": level_plane(right_view, card, frame.shape),
        "left_target": level_plane(left_targets, card, frame.shape),
        "right_target": level_plane(right_targets, card, frame.shape),
        "left_grey": left_grey, "right_grey": right_grey,
        "left_target_grey": level_to_grey(left_targets, card, frame.shape),
        "right_target_grey": level_to_grey(right_targets, card, frame.shape),
    }
    return report, arrays
