"""Make a top-down image from the reconstruction.

Usage: python make_topdown.py scene/output

Shift + left click 3 spread-out floor points, then use the side panel.
The floor points should form a triangle. Use Undo to change a point.
Writes topdown.png, points_leveled.ply, and centers_leveled.npy in the same folder.
The leveled exports keep the full 3D scene before height filtering. Originals are left alone.
With a scale, the floor is re-fit to all the points near it after the 3 clicks (see flatten_floor).

Uses the scale in measurements.json if available, otherwise stays in VGGT units.
"""
import argparse
import json
import os

import cv2
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui

from view_ply import CloudViewer, PickedPoints

MAP_SIZE = 900
FLOOR_NAMES = ["F1", "F2", "F3"]
FLOOR_COLORS = [[0.1, 0.4, 1.0], [0.0, 0.7, 0.3], [0.7, 0.2, 0.8]]

# ----------------------------------------------------------------------------------------------------

# read originals so we do not accidentally scale the metric files again
def load_scene(out_dir):
    cloud = o3d.io.read_point_cloud(os.path.join(out_dir, "points.ply"))
    with np.load(os.path.join(out_dir, "cameras.npz")) as cams:
        centers = cams["centers"].copy()
    xyz = np.asarray(cloud.points)
    if len(xyz) < 3 or len(centers) == 0 or not np.isfinite(centers).all():
        raise ValueError("Need a point cloud and valid camera positions.")

    # run_vggt appends the camera positions; remove those from the scene
    if len(xyz) > len(centers) and np.allclose(xyz[-len(centers):], centers, atol=6e-6, rtol=0):
        cloud = cloud.select_by_index(list(range(len(xyz) - len(centers))))
    cloud.remove_non_finite_points()
    if len(cloud.points) < 3:
        raise ValueError("Too few valid points.")

    scale, unit = 1.0, "VGGT units"
    path = os.path.join(out_dir, "measurements.json")
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)["scale_m_per_unit"]
        if saved is not None:
            if not np.isfinite(saved) or saved <= 0:
                raise ValueError("Saved scale must be positive and finite.")
            scale, unit = saved, "meters"
    cloud.points = o3d.utility.Vector3dVector(np.asarray(cloud.points) * scale)
    return cloud, centers * scale, unit



# use the selected floor as z=0; transform the camera path the same way
def align_floor(xyz, centers, floor):
    a, b, c = floor
    x = b - a
    z = np.cross(x, c - a) # perpendicular to the floor
    if np.linalg.norm(x) < 1e-10 or np.linalg.norm(z) <= 1e-6*np.linalg.norm(x)*np.linalg.norm(c-a):
        raise ValueError("Pick floor points farther apart and not in a line.")
    x /= np.linalg.norm(x)
    z /= np.linalg.norm(z)
    if np.median((centers - a) @ z) < 0:
        z = -z # cameras should be above the floor
    rotation = np.array([x, np.cross(z, x), z])
    return (xyz - a) @ rotation.T, (centers - a) @ rotation.T

def flatten_floor(pts, centers, band=0.15, keep=0.04, rounds=4):
    """Correct small errors in the floor: the floor plane came from 3 clicked points, so it can be a few
    cm off or slightly tilted when only points within floor_tol in fit_box.py only counts as floor.

    Fits a plane z = a*x + b*y + c to the points near z = 0 and subtracts it, so the floor really is z = 0.
    The camera centers get the same correction. band and keep are in meters, so only use this on a scaled cloud.
    Returns the corrected points and centers, the tilt (deg) and offset (m).
    """
    pts = pts.copy() # the point cloud
    z0 = pts[:, 2].copy() # z of every point = height above the floor
    near_mask = np.abs(z0) < band # candidates, within 15cm of the clicked floor
    
    if near_mask.sum() < 100:
        return pts, centers, 0.0, 0.0 # too few points near the floor to say anything
    
    # plane is z = ax + by + c so we want [x, y, 1] * [a, b, c] = a*x + b*y + c*1
    # we are trying to find a, b, c 
    xy1 = np.c_[pts[:, :2], np.ones(len(pts))]
    coef = np.array([0.0, 0.0, np.median(z0[near_mask])]) # start guess as plane with no tilt at median near floor height
    for _ in range(rounds):
        # picks out the points to use for the next plane fit: points that are near the clicked floor
        # AND within keep/4cm of the current plane guess so that things that aren't floor 
        close = near_mask & (np.abs(z0 - xy1 @ coef) < keep) # xy1 @ coef = plane's z, z0 - xy1 @ coef = how far each point is above the plane
        if close.sum() < 100:
            break
        # finds coef that makes xy1[close] @ coef ≈ z0[close], as close as possible like chair leg is not included
        # new plane is at least as good as the old one (since previous guess is one of the planes being searched over)! 
        coef, *_ = np.linalg.lstsq(xy1[close], z0[close], rcond=None)
    pts[:, 2] = z0 - xy1 @ coef # corrects every point's height in the cloud with its height above the fitted floor
    tilt = np.degrees(np.arctan(np.hypot(coef[0], coef[1])))
    centers = centers.copy()
    centers[:, 2] -= np.c_[centers[:, :2], np.ones(len(centers))] @ coef # same correction for the camera path
    return pts, centers, float(tilt), float(coef[2])

# ----------------------------------------------------------------------------------------------------

# count points from above, then draw the camera path on the same image
def save_map(path, xyz, centers, unit):
    xy = xyz[:, :2]
    lo, hi = np.percentile(xy, [0.5, 99.5], axis=0) # ignore a few stray points
    lo = np.minimum(lo, centers[:, :2].min(axis=0))
    hi = np.maximum(hi, centers[:, :2].max(axis=0))
    size = (hi - lo).max()
    if size < 1e-10:
        raise ValueError("Map has no horizontal extent.")
    # square bounds keep distances the same scale in both directions
    middle = (lo + hi) / 2
    lo, hi = middle - size*.55, middle + size*.55
    counts, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=MAP_SIZE,
                                 range=((lo[1], hi[1]), (lo[0], hi[0])))
    maximum = max(float(np.percentile(counts[counts > 0], 98)), 1.)
    brightness = np.clip(np.log1p(counts) / np.log1p(maximum), 0, 1)
    gray = (255 - 220*brightness[::-1]).astype(np.uint8) # image rows go down, so flip y
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    pixels = (centers[:, :2] - lo) / (hi - lo) * (MAP_SIZE - 1)
    pixels[:, 1] = MAP_SIZE - 1 - pixels[:, 1]
    track = np.rint(pixels).astype(np.int32).reshape(-1, 1, 2)
    if len(track) > 1:
        cv2.polylines(image, [track], False, (0, 120, 255), 2)
    cv2.circle(image, tuple(track[0, 0]), 5, (0, 150, 0), -1)
    cv2.circle(image, tuple(track[-1, 0]), 5, (160, 0, 160), -1)
    cv2.putText(image, f"Map width: {size*1.1:.2f} {unit}", (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
    if not cv2.imwrite(path, image):
        raise OSError(f"Could not save {path}")
    return image # also show this same image in the viewer


# ----------------------------------------------------------------------------------------------------

class TopdownViewer(CloudViewer):
    """Same 3D view and side panel as the measurement viewer, with floor picks."""

    def __init__(self, out_dir, cloud, centers, unit):
        super().__init__(cloud, title="Make a top-down map")
        self.out_dir, self.centers, self.unit = out_dir, centers, unit
        self.points = PickedPoints(self, "floor", FLOOR_NAMES, FLOOR_COLORS)
        self.map_mode = False
        self.preview = gui.ImageWidget()
        self.preview.visible = False
        self.window.add_child(self.preview)
        self.widget.set_on_mouse(self.on_mouse) # reuse their shift-click picking
        self.build_panel()
        self.refresh()

    # AI disclosure: This function was written with AI assistance.
    def build_panel(self):
        em = self.add_side_panel()
        self.panel.add_child(gui.Label("1. Pick the floor"))
        self.panel.add_child(gui.Label("Shift + left click 3 floor points.\n"
                                       "Spread them out into a triangle.\n"
                                       "Avoid furniture and points in a line.\n\n"
                                       "Move: W/S, A/D, E/Q.\n"
                                       "Rotate: arrows. Reset: R.\n"
                                       "Click the 3D view first."))
        self.labels = [gui.Label("") for _ in FLOOR_NAMES]
        for label, color in zip(self.labels, FLOOR_COLORS):
            label.text_color = gui.Color(*color)
            self.panel.add_child(label)
        undo = gui.Button("Undo last point")
        undo.set_on_clicked(self.undo)
        self.panel.add_child(undo)
        self.panel.add_fixed(em)

        self.panel.add_child(gui.Label("2. Choose a height slice"))
        self.panel.add_child(gui.Label("Defaults fill in after 3 picks.\n"
                                       "Adjust to hide floor or ceiling.\n"
                                       "Then press Make map again."))
        self.height_inputs = []
        for name in ["Min", "Max"]:
            self.panel.add_child(gui.Label(f"{name} height above floor ({self.unit})"))
            edit = gui.NumberEdit(gui.NumberEdit.DOUBLE)
            edit.set_limits(0, 1000000)
            edit.decimal_precision = 4
            self.panel.add_child(edit)
            self.height_inputs.append(edit)
        self.panel.add_fixed(em)

        self.make_button = gui.Button("Make map + save PNG")
        self.make_button.set_on_clicked(self.make_map)
        self.panel.add_child(self.make_button)
        self.back_button = gui.Button("Back to 3D")
        self.back_button.set_on_clicked(self.show_cloud)
        self.panel.add_child(self.back_button)
        self.panel.add_child(gui.Label("Map: orange = camera path\n"
                                       "Green = start, purple = end.\n"
                                       "Blank areas may be unobserved."))
        self.status = gui.Label("")
        self.panel.add_child(self.status)

    def on_layout(self, context):
        super().on_layout(context)
        if hasattr(self, "preview"):
            r = self.widget.frame
            side = min(r.width, r.height) # keep the square PNG square
            self.preview.frame = gui.Rect(r.x + (r.width-side)//2, r.y + (r.height-side)//2, side, side)

    def refresh(self, status=""):
        for i, label in enumerate(self.labels):
            label.text = f"{FLOOR_NAMES[i]}: {self.points.describe(i)}"
        self.make_button.enabled = len(self.points) == 3
        self.back_button.enabled = self.map_mode
        self.status.text = status
        self.redraw()

    def add_pick(self, kp, cloud_i):
        if self.map_mode:
            return
        if len(self.points) == 3:
            return self.refresh("Already 3 points.\nUndo one to change the floor.")
        position, shown = self.pick_position(kp, cloud_i)
        if position is None:
            return self.refresh("Nothing there. Click on the cloud.")
        if self.points.contains(position):
            return self.refresh("Pick a different point.")
        self.points.add(position.copy(), shown, kp)
        if len(self.points) == 3:
            try:
                xyz, _ = align_floor(self.xyz, self.centers, self.floor_points())
                height = np.percentile(xyz[:, 2], 98)
                self.height_inputs[0].double_value = max(0., height*.03)
                self.height_inputs[1].double_value = max(0., height*.95)
            except ValueError as error:
                return self.refresh(str(error))
        self.refresh()

    def floor_points(self):
        return np.array([position for position, _ in self.points])

    def undo(self):
        self.show_cloud()
        if self.points:
            self.points.remove_last()
        self.refresh()

    def show_cloud(self):
        self.map_mode = False
        self.preview.visible = False
        self.widget.visible = True
        self.refresh()

    def make_map(self):
        try:
            if len(self.points) != 3:
                return self.refresh("Pick 3 floor points first.")
            xyz, centers = align_floor(self.xyz, self.centers, self.floor_points())
            # 3 clicks can leave the floor a little tilted, so refit it to all the points near it
            correction = ""
            if self.unit == "meters": # the thresholds are in meters
                xyz, centers, tilt, offset = flatten_floor(xyz, centers)
                correction = f"\nFloor correction: tilt {tilt:.1f} deg,\noffset {offset*100:+.1f} cm."
                print(f"floor correction: tilt {tilt:.1f} deg, offset {offset*100:+.1f} cm (how far the picked floor was off)")
            # keep the whole leveled cloud for box fitting, before the height slice
            leveled = o3d.geometry.PointCloud(self.pcd)
            leveled.points = o3d.utility.Vector3dVector(xyz)
            bottom, top = [edit.double_value for edit in self.height_inputs]
            if not np.isfinite([bottom, top]).all() or not 0 <= bottom < top:
                return self.refresh("Max height must exceed min height.")
            xyz = xyz[(xyz[:, 2] >= bottom) & (xyz[:, 2] <= top)]
            if len(xyz) == 0:
                return self.refresh("No points in this slice.\nAdjust the heights or floor picks.")
            path = os.path.join(self.out_dir, "topdown.png")
            image = save_map(path, xyz, centers, self.unit)
            if not o3d.io.write_point_cloud(os.path.join(self.out_dir, "points_leveled.ply"), leveled):
                raise OSError("Could not save the leveled cloud.")
            np.save(os.path.join(self.out_dir, "centers_leveled.npy"), centers)
            # preview exactly what was saved, rather than opening another window
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.preview.update_image(o3d.geometry.Image(np.ascontiguousarray(rgb)))
            self.map_mode = True
            self.widget.visible = False
            self.preview.visible = True
            self.refresh("Saved map, leveled cloud,\nand leveled camera centers." + correction)
            print(f"wrote {path}")
        except (ValueError, OSError, RuntimeError) as error:
            self.refresh(str(error))

# ----------------------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", help="folder written by run_vggt.py")
    args = p.parse_args()
    cloud, centers, unit = load_scene(args.out_dir)
    gui.Application.instance.initialize()
    viewer = TopdownViewer(args.out_dir, cloud, centers, unit)
    gui.Application.instance.run()


if __name__ == "__main__":
    main()
