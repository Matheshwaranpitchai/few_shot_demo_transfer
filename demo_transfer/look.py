"""Find a Skill's objects in an External Camera picture with DINOv2 alone (DESIGN: Execution step 2). No Empty
Scene needed. Ported from ordt2's replay.py (find_objects, fine_outline), measured there against SAM outlines:
footprint centres within ~1 mm, turns within ~2 deg, and its few big differences were SAM's mistakes.

references(skill, folder, embedder) -> {name: {"patches" (K, 384), "area_px", "floor_mm2", "height"}}
  from each object's looks (the Demonstration's whole picture and the object's mask in it)
find_objects(image, refs, embedder, to_table, lens, T_base_external, plane)
  -> [{"name", "outline" (N, 2) px, "similarity"}]
  per name: its reference patches against every patch of the picture (within reach); each connected region of alike
  patches is a copy if its best patch is >= REGION_MIN_SIM and it covers >= REGION_MIN_SIZE times the object's size;
  its outline comes from a fine pass (DINO again on a crop around it). Untested: copies touching each other.
"""

import cv2
import numpy as np

from demo_transfer.detect import MAX_REACH_M, centre_of, footprint, project

INSIDE_SHARE = 0.8  # a reference patch must lie at least this much inside the object's mask
SPOT_LEVEL, SPOT_SHARE = 0.5, 0.75  # a patch belongs to a region if its similarity is at least both: this, this x best
REGION_MIN_SIM = 0.7  # a region is a copy only if its best patch is at least this like the object...
REGION_MIN_SIZE = 1.0  # ...and it covers at least this many times the object's size (smaller: rims, reflections)
CROP_SIDE = 3.0  # the fine pass: DINO again on a crop this many times the region (patches ~5x smaller)
AREA_CUTS = 8  # the fine similarity map is cut at this many levels; the footprint area nearest the Skill's wins
SAME_SPOT_SHARE = 0.5  # two regions overlapping by more than this share: one spot, the better match kept


def patch_refs(grid, mask):
    """The patch vectors (K, D) of `grid` (rows, columns, D) lying inside `mask` (the picture's size)."""
    rows, columns = grid.shape[:2]
    share = cv2.resize((np.asarray(mask) > 0).astype(np.uint8) * 255, (columns, rows),
                       interpolation=cv2.INTER_AREA) / 255.0
    inside = share >= INSIDE_SHARE
    if inside.sum() < 2:  # a small object: no patch lies fully inside, take the most-inside ones
        inside = share >= 0.5 * share.max()
    return grid[inside]


def references(skill, folder, embedder):
    refs = {}
    grids = {}  # one DINO pass per picture, shared by its objects
    for name, entry in skill["objects"].items():
        looks = entry.get("looks", [])
        if not looks:
            continue
        patches, areas = [], []
        for look in looks:
            if look["scene"] not in grids:
                grids[look["scene"]] = embedder.grid(cv2.imread(str(folder / look["scene"])))
            mask = cv2.imread(str(folder / look["mask"]), cv2.IMREAD_GRAYSCALE)
            patches.append(patch_refs(grids[look["scene"]], mask))
            areas.append(cv2.countNonZero(mask))
        refs[name] = {"patches": np.concatenate(patches), "area_px": float(max(areas)),
                      "floor_mm2": float(np.median(entry["floor_mm2"])), "height": entry.get("height_m") or 0.0}
    return refs


def _reach(shape, grid_shape, to_table):
    """(rows, columns) bool: the patches whose middle shows the table within reach."""
    (height, width), (rows, columns) = shape, grid_shape
    x, y = np.meshgrid((np.arange(columns) + 0.5) * width / columns, (np.arange(rows) + 0.5) * height / rows)
    table = to_table(np.c_[x.ravel(), y.ravel()])
    return (np.linalg.norm(table[:, :2], axis=1) < MAX_REACH_M).reshape(rows, columns)


def _top(xy, height, plane):
    """The base-frame point at table position xy, `height` above the table."""
    n, d = np.asarray(plane[:3]), plane[3]
    on_table = np.r_[xy, -(n[0] * xy[0] + n[1] * xy[1] + d) / n[2]]
    return on_table + height * n


def fine_outline(image, region, similarity, level, ref, embedder, to_table, lens, T_base_external, plane, size):
    """The object's outline (N, 2) px from one coarse region, or None. Shape: the smooth fine similarity map cut where
    the footprint area comes closest to the Skill's. Place: the blocky fine region's footprint centre (measured more
    accurate), so the smooth outline is shifted in the picture to put its footprint centre there."""
    height_px, width_px = image.shape[:2]
    rows, columns = similarity.shape
    height = ref["height"]
    r, c = np.nonzero(region)
    px = np.c_[(c + 0.5) * width_px / columns, (r + 0.5) * height_px / rows]
    weights = similarity[r, c] - level + 1e-6
    centre = (px * weights[:, None]).sum(axis=0) / weights.sum()

    # The crop: CROP_SIDE times the region's span (+ one patch), in the grid's shape, around the weighted centre.
    span = px.max(axis=0) - px.min(axis=0) + width_px / columns
    crop_w = max(span[0], span[1] * size[0] / size[1]) * CROP_SIDE
    crop_h = crop_w * size[1] / size[0]
    x0, y0 = centre[0] - crop_w / 2, centre[1] - crop_h / 2
    sx, sy = size[0] / crop_w, size[1] / crop_h
    crop = cv2.warpAffine(image, np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy]]), size,
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fine = embedder.grid(crop)
    fine_sim = (fine.reshape(-1, fine.shape[2]) @ ref["patches"].T).max(axis=1).reshape(fine.shape[:2])
    fine_level = max(SPOT_LEVEL, SPOT_SHARE * fine_sim.max())
    middle = (centre - [x0, y0]) * [sx, sy]

    def pick(mask):
        """The piece of `mask` (crop pixels) nearest the coarse centre, as an outline in picture pixels."""
        count, labels = cv2.connectedComponents(mask.astype(np.uint8))
        best = None
        for number in range(1, count):
            ys, xs = np.nonzero(labels == number)
            distance = np.hypot(xs.mean() - middle[0], ys.mean() - middle[1])
            if best is None or distance < best[0]:
                best = (distance, number)
        if best is None:
            return None
        piece = (labels == best[1]).astype(np.uint8)
        outline = max(cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        outline = outline.reshape(-1, 2).astype(np.float64)
        return np.c_[x0 + outline[:, 0] / sx, y0 + outline[:, 1] / sy]

    def area_mm2(xy):
        return cv2.contourArea((xy * 1000).astype(np.float32).reshape(-1, 1, 2))

    smooth = cv2.resize(fine_sim.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    shape = None
    for cut in np.linspace(fine_level, fine_sim.max() - 0.02, AREA_CUTS):
        outline = pick(smooth >= cut)
        if outline is None:
            continue
        floor = footprint(outline, to_table, height)
        miss = abs(np.log(max(area_mm2(floor), 1.0) / ref["floor_mm2"]))  # twice and half as big count the same
        if shape is None or miss < shape[0]:
            shape = (miss, outline, floor)
    if shape is None:
        return None
    _, outline, floor = shape

    blocky = pick(cv2.resize((fine_sim >= fine_level).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0)
    if blocky is not None:
        # Move the smooth outline by the pixel step between the two footprint centres, seen at the top's height.
        ends = np.array([_top(centre_of(floor), height, plane),
                         _top(centre_of(footprint(blocky, to_table, height)), height, plane)])
        outline = outline + np.diff(project(ends, lens, T_base_external), axis=0)[0]
    return outline


def find_objects(image, refs, embedder, to_table, lens, T_base_external, plane):
    grid = embedder.grid(image)
    rows, columns = grid.shape[:2]
    height_px, width_px = image.shape[:2]
    size = (columns * 14, rows * 14)
    reach = _reach((height_px, width_px), (rows, columns), to_table)
    patch_area = (width_px / columns) * (height_px / rows)
    candidates = []
    for name, ref in refs.items():
        similarity = np.where(reach, (grid.reshape(-1, grid.shape[2]) @ ref["patches"].T).max(axis=1)
                              .reshape(rows, columns), 0.0)
        level = max(SPOT_LEVEL, SPOT_SHARE * similarity.max())
        count, labels = cv2.connectedComponents((similarity >= level).astype(np.uint8))
        for number in range(1, count):
            region = labels == number
            best = float(similarity[region].max())
            if best < REGION_MIN_SIM or region.sum() < REGION_MIN_SIZE * ref["area_px"] / patch_area:
                continue
            outline = fine_outline(image, region, similarity, level, ref, embedder, to_table, lens, T_base_external,
                                   plane, size)
            # A region reaching into reach only at its near edge: the object itself stands beyond it.
            if outline is None or np.linalg.norm(centre_of(footprint(outline, to_table, ref["height"]))) > MAX_REACH_M:
                continue
            mask = np.zeros((height_px, width_px), np.uint8)
            cv2.fillPoly(mask, [np.round(outline).astype(np.int32).reshape(-1, 1, 2)], 255)
            candidates.append({"name": name, "mask": mask, "outline": outline, "similarity": best})
    found = []
    for candidate in sorted(candidates, key=lambda c: -c["similarity"]):  # best match first
        if any(cv2.countNonZero(candidate["mask"] & f["mask"])
               > SAME_SPOT_SHARE * cv2.countNonZero(candidate["mask"] | f["mask"]) for f in found):
            continue
        found.append(candidate)
    return found
