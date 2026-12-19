"""Recover metric scale for a VGGT reconstruction from pairs of points a known distance apart.

Usage:
    python scale_cloud.py scene/output
    python scale_cloud.py scene/output --load    # start from the measurements saved last time

The window shows the point cloud plus the numbered keypoints from find_keypoints.py
(yellow = weak, red = strong). In the window:
    shift + left click   pick a point (2 at a time)
                         - click on or near a keypoint ball to use that keypoint
                         - click anywhere else on the cloud to use your own point
    drag / scroll        rotate / zoom (ctrl + drag to pan)
    W/S, A/D, E/Q        move forward/back, left/right, up/down   (click the 3D view first)
    arrow keys           rotate the view
    R                    reset the view

To add a measurement: pick 2 points, type the real distance between them into the panel on the
right, and press "Add measurement". Repeat for as many pairs as you like. Each pair gives its own
scale (real distance / cloud distance), and the scale used is the MEDIAN of them (measurements.py),
so one bad measurement doesn't spoil it. Pairs that disagree with the median by more than 10% are
marked with "!", and any pair can be selected in the list and removed.

Once there is a scale, picking 2 points also shows what distance the scale predicts between them,
which is a way to check the scale against something you measured. "Save" writes the files;
nothing is written before that.

Writes (in the same folder):
    points_metric.ply      point cloud in meters
    cameras_metric.npz     cameras in meters
    measurements.json      the scale factor, plus every measured pair it came from: the two points
                           (keypoint numbers and 3D positions), their real and cloud distances

The window is the CloudViewer from view_ply.py, which also works out what was clicked;
this file adds the side panel and decides what to do with each pick.
"""

# ----------------------------------------------------------------------------------------------------

import argparse
import os

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui

from measurements import Measurements
from view_ply import CloudViewer, PickedPoints, FLIP

PICK_NAMES = ["A", "B"]
PICK_COLORS = [[0.1, 0.4, 1.0], [0.0, 0.7, 0.3]] # A = blue, B = green
PAIR_COLOR = [1.0, 0.6, 0.2] # measurements already added are drawn as orange lines


# ----------------------------------------------------------------------------------------------------

# AI generated
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", help="folder containing points.ply and cameras.npz from run_vggt.py")
    p.add_argument("--no_keypoints", action="store_true",
                   help="don't show the keypoints from find_keypoints.py")
    p.add_argument("--load", action="store_true",
                   help="start from the measurements saved in measurements.json by an earlier Save")
    return p.parse_args()


def load_measurements(out_dir, kps):
    """Read the measurements an earlier Save wrote to measurements.json (for --load).

    Returns None if there is no measurements.json yet, so the window starts empty as without --load.
    Stops with an error if a saved keypoint is no longer where it was, which happens when
    find_keypoints.py / run.sh ran again after the save and renumbered the keypoints.
    """
    path = os.path.join(out_dir, "measurements.json")
    if not os.path.exists(path):
        print(f"--load: no {path} yet -> starting with no measurements")
        return None
    references = Measurements.load(path)
    kp_xyz = np.asarray(kps.points) if kps is not None else np.zeros((0, 3))
    for p in references.get_pairs():
        for kp, xyz in [(p.get("a"), p.get("a_xyz")), (p.get("b"), p.get("b_xyz"))]:
            if xyz is None:
                raise SystemExit(f"--load: {path} has no point positions, so it can't be loaded.")
            if kp >= 0 and kps is None:
                raise SystemExit(f"--load: {path} uses keypoints, so it can't be loaded with --no_keypoints.")
            if kp >= 0 and (kp >= len(kp_xyz) or not np.allclose(kp_xyz[kp], xyz, atol=1e-4)):
                raise SystemExit(f"--load: keypoint #{kp} in {path} doesn't match keypoints.ply. "
                                 f"The keypoints have changed since it was saved; run without --load.")
    print(f"loaded {len(references.get_pairs())} measurements from {path}")
    return references

# Wrote ourselves
def scale_cameras(cams, scale):
    # scale camera data into meters
    extrinsic = cams["extrinsic"].copy() # (S, 3, 4)
    extrinsic[:, :, 3] *= scale # rotations R don't change with scale, only translations t do.
    centers = cams["centers"] * scale # (S, 3)
    intrinsic = cams["intrinsic"] # (S, 3, 3), intrinsics are in pixels, so they don't change
    return extrinsic, intrinsic, centers

# Wrote ourselves
def point_name(kp):
    # short name of a measured point: its keypoint number, or "own" for your own point
    return f"kp{kp}" if kp >= 0 else "own"

# AI generated
def save_scaled(out_dir, pcd, references):
    """Write everything out in meters, using the scale from the measured pairs.

    references: the Measurements holding every pair. Its get_scale() is the median over the pairs.
    """
    scale = references.get_scale()

    # scale point cloud (scaling around the origin = first camera, which is fine)
    written = ["points_metric.ply", "cameras_metric.npz", "measurements.json"]
    metric = o3d.geometry.PointCloud(pcd)
    metric.points = o3d.utility.Vector3dVector(np.asarray(pcd.points) * scale)
    o3d.io.write_point_cloud(os.path.join(out_dir, "points_metric.ply"), metric)

    # scale cameras
    cams = np.load(os.path.join(out_dir, "cameras.npz"))
    extrinsic, intrinsic, centers = scale_cameras(cams, scale)
    np.savez(os.path.join(out_dir, "cameras_metric.npz"),
             extrinsic=extrinsic, intrinsic=intrinsic, centers=centers)

    # save the scale factor itself, plus the pairs it was measured from: keypoint numbers (-1 = own point),
    # 3D positions in unscaled VGGT units, real and cloud distances
    references.save(os.path.join(out_dir, "measurements.json"))

    print(f"wrote {', '.join(written)} to {out_dir}")


# ----------------------------------------------------------------------------------------------------

class ScalePicker(CloudViewer):
    """The viewer from view_ply.py, plus a panel on the right for the picks and the distance."""
    
    # Wrote ourselves
    def __init__(self, out_dir, pcd, kps, references=None):
        super().__init__(pcd, kps, title="Scale the cloud")
        self.out_dir = out_dir
        # the 2 points A and B being picked right now: entries of (3D position in VGGT units, keypoint number or -1)
        self.picks = PickedPoints(self, "pick", PICK_NAMES, PICK_COLORS)
        # every measurement added so far (or loaded with --load). The scale is the median over them (see measurements.py)
        self.references = references if references is not None else Measurements()
        self.pair_labels = [] # the "1", "2", ... labels drawn in the 3D view, one per measurement
        self.saved = False # set once the user saves

        # rough size of the cloud per axis (ignoring the outermost 1% of points), to show in meters later
        lo, hi = np.percentile(self.xyz, [1, 99], axis=0)
        self.extent = hi - lo

        self.widget.set_on_mouse(self.on_mouse) # callback that runs for every mouse event over it:
                                                # ex: button presses, releases, drags, etc...
        self.build_panel()
        self.draw_measurements() # draws any loaded measurements (nothing for a fresh start)
        self.refresh()
        
    # Wrote ourselves
    # sync self.scale with self.references.get_scale()
    @property
    def scale(self):
        """Meters per VGGT unit: the median over the measurements, or None until the scale is applied."""
        return self.references.get_scale()

    # ----------------------------------------------------------------------------------------------------

    # Wrote ourselves
    def build_panel(self):
        em = self.add_side_panel() # empty self.panel on the right of the 3D view (see CloudViewer). em = font size

        self.panel.add_child(gui.Label("1. Pick 2 points"))
        self.panel.add_child(gui.Label("Shift + left click on the cloud. Click on or near a numbered ball to use that keypoint.\n"
                                       "Move: W/S, A/D, E/Q. Rotate: arrows.\n"
                                       "Reset the view: R.\n"
                                       "(click the 3D view on the left first)"))
        # selected points A (blue) and B (green)
        self.pick_labels = [gui.Label(""), gui.Label("")]
        for label, color in zip(self.pick_labels, PICK_COLORS):
            label.text_color = gui.Color(*color)
            self.panel.add_child(label)
            
        # cloud distance between
        self.cloud_dist_label = gui.Label("")
        self.panel.add_child(self.cloud_dist_label)
        
        self.panel.add_fixed(em)
        
        # real distance input
        self.panel.add_child(gui.Label("2. Real distance between them"))
        row = gui.Horiz(0.5 * em) # horizontal layout container, gap
        self.real_dist = gui.NumberEdit(gui.NumberEdit.DOUBLE)
        self.real_dist.set_limits(0, 1000)
        self.real_dist.decimal_precision = 3
        row.add_child(self.real_dist)
        row.add_child(gui.Label("meters"))
        self.panel.add_child(row)
        # adds the pair to the measurements, and clears A and B for the next pair
        self.add_button = gui.Button("Add measurement")
        self.add_button.set_on_clicked(self.add_measurement) # callback runs when add measurement button is clicked
        self.panel.add_child(self.add_button)

        self.panel.add_fixed(em)
        
        # the measurements added so far, and the resulting scale they give (median over them)
        self.panel.add_child(gui.Label("3. Measurements\n(points: real m -> m per unit)"))
        self.pair_list = gui.ListView() # one row per measurement. Click a row to select it
        self.pair_list.set_max_visible_items(5)
        self.panel.add_child(self.pair_list)
        self.remove_button = gui.Button("Remove selected measurement")
        self.remove_button.set_on_clicked(self.remove_measurement) # callack runs when the remove measurement button is clicked
        self.panel.add_child(self.remove_button)
        self.scale_label = gui.Label("")
        self.panel.add_child(self.scale_label)

        self.panel.add_fixed(em)

        # save the scaled files
        self.panel.add_child(gui.Label("4. Save"))
        self.save_button = gui.Button("Save")
        self.save_button.set_on_clicked(self.save)
        self.panel.add_child(self.save_button)
        self.status = gui.Label("")
        self.panel.add_child(self.status)

        self.panel.add_fixed(em)

        # undo button, for the points being picked
        self.undo_button = gui.Button("Undo last pick")
        self.undo_button.set_on_clicked(self.undo)
        self.panel.add_child(self.undo_button)

    # started with writing ourselves but it became too many labels to track
    # AI generated
    def refresh(self, status=""):
        # update the panel text to match the current picks and measurements
        pairs = self.references.get_pairs()
        
        # step 1 pick labels
        for i, label in enumerate(self.pick_labels):
            label.text = f"Point {PICK_NAMES[i]}: {self.picks.describe(i)}" # keypoint #, your own point, or not picked yet
                
        # step 1 case after 2 picks: distance in cloud, and what the current scale says that is in meters
        # (compare that against a distance you measured to check the scale)
        if len(self.picks) == 2:
            text = f"Distance in the cloud: {self.picks.distance():.4f} units\n"
            
            # what the distance between the picks are at the current scale
            if self.scale is None:
                text += "At the current scale: no scale yet"
            else:
                text += f"At the current scale: {self.picks.distance() * self.scale:.3f} m"
            self.cloud_dist_label.text = text
        else:
            self.cloud_dist_label.text = "Distance in the cloud: -\nAt the current scale: -"
            
        # undo button only useful if there something to undo, distable otherwise
        self.undo_button.enabled = len(self.picks) > 0
        
        # can add a measurement once there are 2 picks
        self.add_button.enabled = len(self.picks) == 2
            
        # step 3 list of measurements, one row each. "!" marks the ones far from the median
        outliers = self.references.get_outliers()
        rows = []
        for i, p in enumerate(pairs):
            mark = " !" if i in outliers else ""
            rows.append(f"{i + 1}. {point_name(p['a'])} - {point_name(p['b'])}: {p['real']:.3f} -> {p['ratio']:.4f}{mark}")
        self.pair_list.set_items(rows)
        self.remove_button.enabled = len(pairs) > 0

        # step 3 scale: median over the measurements, plus a sanity check on the size of the room
        if self.scale is None:
            self.scale_label.text = "Scale: no measurements yet\n\n"
        else:
            w, h, d = self.extent * self.scale
            text = (f"Scale: {self.scale:.4f} m per unit\n"
                    f"(median of {len(pairs)} measurement{'s' if len(pairs) > 1 else ''})\n"
                    f"Cloud spans about {w:.2f} x {h:.2f} x {d:.2f} m")
            if len(outliers) == len(pairs): # only happens with 2 measurements: the median is halfway between them
                text += "\n! The 2 measurements disagree by more than 10%. Add a third to see which is off."
            elif outliers:
                text += "\n! = more than 10% from the median. Check it, or remove it."
            self.scale_label.text = text
            
        # can save once there is a scale
        self.save_button.enabled = self.scale is not None
        
        # status line at the bottom of the panel
        self.status.text = status
        
        self.redraw() # recompute layout and repaint (see CloudViewer)

    # AI generated
    def draw_measurements(self):
        # draw every measurement as a numbered line between its 2 points. Called after one is added or
        # removed: it wipes the old lines and draws them all again, so the numbers always match the list
        for i in range(len(self.pair_labels)):
            self.widget.scene.remove_geometry(f"measurement_{i}")
        for label in self.pair_labels:
            self.widget.remove_3d_label(label)
        self.pair_labels = []

        for i, p in enumerate(self.references.get_pairs()):
            ends = np.array([p["a_xyz"], p["b_xyz"]]) * FLIP # display coords, since y and z are flipped
            self.add_line(f"measurement_{i}", ends[0], ends[1], PAIR_COLOR)
            self.pair_labels.append(self.widget.add_3d_label(ends.mean(axis=0), str(i + 1))) # number at the middle

    # ----------------------------------------------------------------------------------------------------

    # Wrote ourselves
    def add_pick(self, kp, cloud_i):
        # called by CloudViewer for every shift + left click
        # kp: keypoint number (-1 = none). cloud_i: cloud point index (None = none)

        # position: original VGGT coords, the 3d points map
        # shown: display coords since y, z is flipped
        position, shown = self.pick_position(kp, cloud_i)
        if position is None:
            return self.refresh("Nothing there. Click on the cloud.")

        # case: trying to pick more than 2 points
        if len(self.picks) == 2:
            return self.refresh("Already 2 points. Add the\nmeasurement, or undo to change one.")

        # case: same scale point chosen
        if self.picks.contains(position):
            return self.refresh("That is the same point as A. Pick a different one.")

        # add to picks, mark it in the 3D view, and update the panel
        self.picks.add(position, shown, kp) # kp is -1 if clicked on own point
        self.refresh()

    # Wrote ourselves
    def undo(self):
        if not self.picks:
            return
        self.picks.remove_last()
        self.refresh()

    # Wrote ourselves
    def add_measurement(self):
        # when the add measurement button is clicked
        real_dist = self.real_dist.double_value
        if len(self.picks) != 2:
            return self.refresh("Pick 2 points first.")
        if real_dist <= 0:
            return self.refresh("Type the real distance first.")

        # one measured pair: its keypoint numbers (-1 = own point), real distance, cloud distance and positions
        (a, kp_a), (b, kp_b) = self.picks
        if self.references.has_pair(kp_a, kp_b, a, b):
            return self.refresh("That pair is already measured.")
        cloud_dist = self.picks.distance() # distance in VGGT's arbitrary units
        self.references.add(kp_a, kp_b, real_dist, cloud_dist, a, b)

        # ready for the next pair: clear A and B and the distance box
        self.picks.clear()
        self.real_dist.double_value = 0
        self.draw_measurements()
        self.refresh("Measurement added. Pick 2 more\npoints to add another, or Save.")

    # Wrote ourselves
    def remove_measurement(self):
        # when the remove button is clicked: remove the measurement selected in the list
        i = self.pair_list.selected_index
        if not 0 <= i < len(self.references.get_pairs()):
            return self.refresh("Click a measurement in the list first.")
        self.references.remove(i)
        self.draw_measurements()
        self.refresh(f"Removed measurement {i + 1}.")

    # Wrote ourselves
    def save(self):
        if self.scale is None:
            return self.refresh("Add a measurement first.")
        save_scaled(self.out_dir, self.pcd, self.references)
        self.saved = True
        self.refresh(f"Saved to {self.out_dir}.\nYou can close the window.")


# ----------------------------------------------------------------------------------------------------

# AI generated
def main():
    args = parse_args()
    ply_path = os.path.join(args.out_dir, "points.ply")
    kp_path = os.path.join(args.out_dir, "keypoints.ply")

    pcd = o3d.io.read_point_cloud(ply_path)
    print(f"loaded {len(pcd.points):,} points from {ply_path}")

    kps = None
    if not args.no_keypoints and os.path.exists(kp_path):
        kps = o3d.io.read_point_cloud(kp_path)
        print(f"loaded {len(kps.points)} keypoints from {kp_path}")
    elif not args.no_keypoints:
        print(f"no {kp_path} (run find_keypoints.py to get keypoints) -> picking on the cloud only")

    references = load_measurements(args.out_dir, kps) if args.load else None

    gui.Application.instance.initialize()
    picker = ScalePicker(args.out_dir, pcd, kps, references)
    gui.Application.instance.run()      # blocks until the window is closed

    if not picker.saved:
        raise SystemExit("Window closed without saving. Nothing was written.")


if __name__ == "__main__":
    main()
