"""Find where a box of a given size fits on the floor of a leveled, metric point cloud.

Run after scale_cloud.py (meters) and make_topdown.py (picks the floor and writes the leveled cloud).

Usage:
    python fit_box.py scene/output --box 0.6 0.4 0.5        # width depth height, meters

Reads:  points_leveled.ply (z = height above floor, m), centers_leveled.npy (camera positions),
        measurements.json (to check the cloud is in meters)
Writes: fit_<W>x<D>x<H>.png   top-down map:
            white  = no data (never seen)
            photo colors = what's there, seen from above
            light blue = floor never seen but ASSUMED free (see step 3 below)
            green  = valid CENTER positions for the box (at some rotation), on floor that was seen
            yellow = valid only if the assumed floor really is free
            orange line = camera path

How it decides:
    1. the floor is cut into square cells (--cell, default 2 cm)
    2. a cell is FREE if floor was seen there (points near z = 0) and nothing sits above it between
       --min_obstacle and the box height. Things higher than the box (ex: a tabletop) don't block it.
    3. hysteresis, like Canny edges: seen free floor is STRONG, a cell with no floor points but also no
       obstacle is WEAK (floor under the person filming). A patch of weak cells is ASSUMED free only if
       it is surrounded by strong floor (at least 80% of its edge). Other weak patches, like unseen
       floor next to furniture or outside the room, stay UNKNOWN and not free
    4. the box footprint is slid over the grid at every rotation (--angle_step): a position is valid
       only if every cell under the footprint is free
"""

# ----------------------------------------------------------------------------------------------------

import argparse
import json
import os

import cv2
import numpy as np


# ----------------------------------------------------------------------------------------------------

# AI generated
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", help="folder with points_leveled.ply")
    p.add_argument("--box", type=float, nargs=3, required=True, metavar=("W", "D", "H"),
                   help="box width, depth, height in meters")
    p.add_argument("--cell", type=float, default=0.02, help="grid cell size (m)")
    p.add_argument("--floor_tol", type=float, default=0.03,
                   help="points with |z| below this count as floor (m)")
    p.add_argument("--min_obstacle", type=float, default=0.05,
                   help="points above this height (and below the box height) are obstacles (m)")
    p.add_argument("--angle_step", type=float, default=15, help="try box rotations every N degrees")
    p.add_argument("--view_top", type=float, default=1.8,
                   help="the picture only shows points below this height (m), so the ceiling is hidden")
    p.add_argument("--fill", type=int, default=2,
                   help="fill floor gaps up to this many cells (sparse clouds leave holes)")
    return p.parse_args()


# ----------------------------------------------------------------------------------------------------

# Wrote ourselves
def to_grid(pts, cell):
    """Map (N, 3) points to grid (row, col) indices. Returns rows, cols, grid shape, and origin."""
    x0, y0 = pts[:, 0].min(), pts[:, 1].min() # smallest x and y in the cloud, the bottom-left corner of the room
    xi = np.floor((pts[:, 0] - x0) / cell).astype(int) # ex: x = 1.37 m with x0 = 0 gives 1.37 / 0.02 = 68.5, column 68
    yi = np.floor((pts[:, 1] - y0) / cell).astype(int)
    shape = (yi.max() + 1, xi.max() + 1)
    col = xi # x -> column: same direction
    row = shape[0] - 1 - yi # y -> row: flipped
    return row, col, shape, (x0, y0)


# AI generated
def disk(radius_cells):
    """Round structuring element for dilation."""
    r = max(int(np.ceil(radius_cells)), 0)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


# ----------------------------------------------------------------------------------------------------

# Wrote ourselves except hystersis was written with AI assistance and small hole filling was AI generated
def build_free_map(pts, cell, box_h, floor_tol, min_obstacle, fill, surround=0.8):
    """Label each cell: free = floor seen AND nothing between min_obstacle and box_h.

    assumed = hysteresis: patches of weak cells (no floor seen, no obstacle) that are surrounded by free floor.
    They are treated as free, but kept separate.

    Returns free, assumed, obstacle, floor_seen (bool grids) and grid info.
    """
    row, col, shape, origin = to_grid(pts, cell)
    z = pts[:, 2]

    floor_seen = np.zeros(shape, np.uint8) # one value per 2 cm cell, 0 = floor not seen here
    on_floor = np.abs(z) < floor_tol # true if the point is within +-3 cm of z = 0, meaning it's a floor point
    floor_seen[row[on_floor], col[on_floor]] = 1

    obstacle = np.zeros(shape, np.uint8)
    in_band = (z > min_obstacle) & (z < box_h) # mask for points the box would hit
    obstacle[row[in_band], col[in_band]] = 1

    # fill small holes in the floor (sparse sampling)
    # cells that had no floor points but are surrounded by floor get switched from 0 to 1
    if fill > 0:
        floor_seen = cv2.morphologyEx(floor_seen, cv2.MORPH_CLOSE, disk(fill))

    free = (floor_seen == 1) & (obstacle == 0)

    # weak cells: no floor seen, but nothing in the way either
    weak = (floor_seen == 0) & (obstacle == 0)

    # hysteresis: a patch of weak cells is assumed free only if it is surrounded by seen free floor,
    # meaning at least `surround` of the patch's outer edge touches free floor (not obstacles or the map edge)
    n, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=4)
    edge = np.zeros(n)                                # per patch: number of cell sides facing out of the patch
    edge_free = np.zeros(n)                           # ... and how many of those face seen free floor
    weak_pad = np.pad(weak, 1)                        # outside the map counts as not weak and not free
    free_pad = np.pad(free, 1)
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        next_weak = weak_pad[1 + dr:1 + dr + shape[0], 1 + dc:1 + dc + shape[1]]
        next_free = free_pad[1 + dr:1 + dr + shape[0], 1 + dc:1 + dc + shape[1]]
        side = weak & ~next_weak
        edge += np.bincount(labels[side], minlength=n)
        edge_free += np.bincount(labels[side & next_free], minlength=n)
    keep = edge_free >= surround * np.maximum(edge, 1)
    keep[0] = False                                   # label 0 is "not weak"
    assumed = keep[labels]
    return free, assumed, obstacle.astype(bool), floor_seen.astype(bool), (shape, origin)


# ----------------------------------------------------------------------------------------------------

# AI generated
def footprint_kernel(w, d, angle_deg, cell):
    """Binary image of the box footprint (w x d meters) rotated by angle, centered in an odd-size kernel."""
    wc, dc = w / cell, d / cell
    k = int(np.ceil(np.hypot(wc, dc))) + 3
    k += (k % 2 == 0)                                 # odd size -> clear center cell
    c = (k - 1) / 2
    a = np.radians(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    corners = np.array([[-wc / 2, -dc / 2], [wc / 2, -dc / 2], [wc / 2, dc / 2], [-wc / 2, dc / 2]])
    corners = corners @ R.T + c
    kernel = np.zeros((k, k), np.uint8)
    cv2.fillPoly(kernel, [np.round(corners).astype(np.int32)], 1)
    return kernel

# AI generated
def find_placements(free, w, d, cell, angle_step):
    """For each rotation, mark every center cell where the whole footprint is on free cells.

    Erosion with the footprint kernel = "min over all cells under the footprint" -> 1 only if all free.
    Returns a bool grid: True where the box fits at some rotation.
    """
    free_u8 = free.astype(np.uint8)
    valid_any = np.zeros(free.shape, bool)
    for angle in np.arange(0, 180, angle_step):       # a rectangle repeats every 180 degrees
        kernel = footprint_kernel(w, d, angle, cell)
        valid = cv2.erode(free_u8, kernel,
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)  # outside the map = not free
        valid_any |= valid.astype(bool)
    return valid_any


# ----------------------------------------------------------------------------------------------------

# AI generated
def topdown_colors(pts, rgb, shape, cell, top):
    """Top-down picture: color of the highest point below `top` in each cell, so the ceiling does not hide the room."""
    row, col, _, _ = to_grid(pts, cell)
    order = np.argsort(pts[:, 2])                     # low -> high, so higher points overwrite lower
    order = order[pts[order, 2] <= top]               # drop the ceiling (and anything else above `top`)
    img = np.full(shape + (3,), 255, np.uint8)
    img[row[order], col[order]] = (np.clip(rgb[order], 0, 1) * 255).astype(np.uint8)[:, ::-1]  # RGB->BGR
    return img

# AI generated
def render(base, valid_seen, valid_assumed, assumed, cell, origin, centers=None, scale=3):
    img = base.copy()
    img[assumed] = (255, 225, 190)                     # BGR light blue: floor assumed free
    green = np.array([60, 200, 60], np.uint8)
    yellow = np.array([0, 215, 255], np.uint8)
    img[valid_seen] = (0.45 * img[valid_seen] + 0.55 * green).astype(np.uint8)
    img[valid_assumed] = (0.45 * img[valid_assumed] + 0.55 * yellow).astype(np.uint8)
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    # camera path (level-frame x, y -> picture pixels, same layout as to_grid)
    if centers is not None and len(centers) > 1:
        px = (centers[:, 0] - origin[0]) / cell * scale
        py = (base.shape[0] - (centers[:, 1] - origin[1]) / cell) * scale
        track = np.round(np.c_[px, py]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [track], False, (0, 120, 255), 1, cv2.LINE_AA)

    # 1 m scale bar
    y_bar = img.shape[0] - 15
    cv2.line(img, (10, y_bar), (10 + int(scale / cell), y_bar), (0, 0, 0), 3)
    cv2.putText(img, "1 m", (10, y_bar - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------------------------------

# AI generated
def load_level(out_dir):
    """Read the leveled cloud written by make_topdown.py. Returns points, colors, camera positions (or None)."""
    import open3d as o3d                              # imported here so the helpers work without it

    ply_path = os.path.join(out_dir, "points_leveled.ply")
    centers_path = os.path.join(out_dir, "centers_leveled.npy")
    scale_path = os.path.join(out_dir, "measurements.json")
    if not os.path.exists(ply_path):
        raise SystemExit(f"no {ply_path}: run make_topdown.py first (pick the floor, then press the map button).")

    # the box is in meters, so the cloud has to be too. make_topdown.py only scales when a scale was saved
    scale = None
    if os.path.exists(scale_path):
        with open(scale_path) as f:
            scale = json.load(f).get("scale_m_per_unit")
    if scale is None:
        raise SystemExit(f"{ply_path} is not in meters. Run scale_cloud.py and save, then make_topdown.py again.")

    pcd = o3d.io.read_point_cloud(ply_path)
    pts = np.asarray(pcd.points)
    rgb = np.asarray(pcd.colors) if pcd.has_colors() else np.full(pts.shape, 0.5)
    centers = np.load(centers_path) if os.path.exists(centers_path) else None
    return pts, rgb, centers

# Wrote some of this, but don't remember what...
# AI generated
def main():
    args = parse_args()
    w, d, h = args.box
    pts, rgb, centers = load_level(args.out_dir)
    print(f"{len(pts):,} points, box {w} x {d} x {h} m")

    # occupancy grid
    free, assumed, obstacle, floor_seen, (shape, origin) = build_free_map(
        pts, args.cell, h, args.floor_tol, args.min_obstacle, args.fill)
    cell_area = args.cell ** 2
    print(f"floor seen: {floor_seen.sum() * cell_area:.2f} m^2, free for this box height: "
          f"{free.sum() * cell_area:.2f} m^2, not seen but assumed free: {assumed.sum() * cell_area:.2f} m^2")

    # placements, first on seen floor only, then also counting the assumed floor
    valid_seen = find_placements(free, w, d, args.cell, args.angle_step)
    valid_all = find_placements(free | assumed, w, d, args.cell, args.angle_step)
    valid_assumed = valid_all & ~valid_seen # valid in valid_all AND NOT valid in valid_seen

    if not valid_all.any():
        print("NO placement found: the box doesn't fit anywhere, even counting the assumed floor.")
    else:
        where = "on seen floor" if valid_seen.any() else "only using assumed floor"
        print(f"FITS {where}: "
              f"{valid_seen.sum() * cell_area:.2f} m^2 on seen floor, "
              f"{valid_assumed.sum() * cell_area:.2f} m^2 more if the assumed floor is free")

    # picture
    base = topdown_colors(pts, rgb, shape, args.cell, args.view_top)
    img = render(base, valid_seen, valid_assumed, assumed, args.cell, origin, centers)
    out_png = os.path.join(args.out_dir, f"fit_{w}x{d}x{h}.png")
    if not cv2.imwrite(out_png, img):
        raise SystemExit(f"could not write {out_png}")
    print(f"wrote {out_png}  (green = valid box centers, yellow = valid only if the light blue assumed floor is free, orange = camera path)")


if __name__ == "__main__":
    main()
