"""
View a .ply point cloud. Usage: python view_ply.py scene/output/points.ply
Also takes in keypoint point cloud: python view_ply.py scene/output/points.ply scene/output/keypoints.ply
Add --measure to open a side panel for measuring distances:
    python view_ply.py scene/output/points_metric.ply scene/output/keypoints.ply --measure
    shift + left click 2 points (on or near a keypoint ball, or anywhere on the cloud) and the panel
    shows the distance between them. A third click starts a new measurement. Nothing is written.
    Distances are in meters once scale_cloud.py has been run on the folder (see measuring_setup below).

In the window:
    drag / scroll        rotate / zoom (ctrl + drag to pan)
    W/S, A/D, E/Q        move forward/back, left/right, up/down
    arrow keys           rotate the view
    R                    reset the view
(if the keys do nothing, click the 3D view once first)

The window itself is the CloudViewer class, which MeasureViewer (below) and scale_cloud.py build on.
Everything those two share lives here: the 3D view, keyboard navigation, the side panel,
working out what was clicked, and PickedPoints (a pair of picked points drawn as labeled balls).

In general, my understanding of how gui works:
1. You have 3D points (numpy arrays).
2. You make geometry from them (`PointCloud`, `TriangleMesh`, `LineSet`).
3. You make a material that says how to draw it (`MaterialRecord`).
4. You add the geometry and material to a scene with `add_geometry`.
5. The scene is the `.scene` of a `SceneWidget` you created (a property of widget).
6. You add the widget to a window.

And then callbacks you register (set_on_layout, set_on_key, set_on_mouse, set_on_tick_event)
are how the program responds to resizing, keys, clicks, etc...
"""
import argparse
import json
import os
import time

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

# ----------------------------------------------------------------------------------------------------

KEYPOINT_SIZE = 0.005 # keypoint ball radius, as a fraction of the scene size
SNAP_RADIUS = 2.0 # a click within this many ball radii of a keypoint (on screen) selects it
CLICK_SLACK = 8 # how many pixels a click may miss a point / keypoint by and still count
PICK_SIZE = 1.5 # radius of a picked point's ball, in keypoint ball radii (bigger, so it wraps a picked keypoint)
LINE_COLOR = [1.0, 0.5, 0.0] # the line between 2 picked points is orange
PANEL_WIDTH = 20 # width of the side panel, in font sizes

MEASURE_NAMES = ["P1", "P2"] # the 2 points picked with --measure
MEASURE_COLOR = [0.6, 0.2, 0.8] # purple
MOVE_STEP = 0.02 # fraction of the scene size moved per key press
TURN_STEP = 5 # degrees rotated per key press

FLIP = np.array([1.0, -1.0, -1.0]) # VGGT/OpenCV axes are y-down; flip y and z so the room is right-side up

MOVE_KEYS = { # key -> steps (forward, right, up)
    gui.KeyName.W: (1, 0, 0), gui.KeyName.S: (-1, 0, 0),
    gui.KeyName.D: (0, 1, 0), gui.KeyName.A: (0, -1, 0),
    gui.KeyName.E: (0, 0, 1), gui.KeyName.Q: (0, 0, -1),
}
TURN_KEYS = { # key -> steps the camera swings (to the right, upward) around what it looks at
    gui.KeyName.RIGHT: (1, 0), gui.KeyName.LEFT: (-1, 0),
    gui.KeyName.UP: (0, 1),    gui.KeyName.DOWN: (0, -1),
}

# ----------------------------------------------------------------------------------------------------

# Initially wrote ourselves but had AI refactor the picking points as this separate class
class PickedPoints:
    """Up to 2 points picked in a CloudViewer, each marked in the 3D view with a colored, labeled ball.

    Used for every pair of picks: the reference points A / B and the check points M1 / M2 in
    scale_cloud.py, and the points P1 / P2 in MeasureViewer.
    """

    def __init__(self, viewer, prefix, names, colors):
        self.viewer = viewer
        self.prefix = prefix # the balls are named "<prefix>_0" and "<prefix>_1" in the scene
        self.names = names # label drawn next to each ball, ex: ["A", "B"]
        self.colors = colors # color of each ball
        self.points = [] # up to 2 entries of (3D position, keypoint number or -1 for your own point)
        self.labels = [] # the labels drawn in the 3D view
        self.shown = [] # where each point is drawn on screen (y and z flipped) as opposed to as opposed to where it actually is in the cloud, for the line between a pair

    # these let the object be used like the list of points: len(picks), picks[0], for position, kp in picks
    def __len__(self):
        return len(self.points)

    def __getitem__(self, i):
        return self.points[i]

    def __iter__(self):
        return iter(self.points)

    def add(self, position, shown, kp):
        # position: where the point is. shown: where it is drawn (y and z flipped). kp: keypoint number or -1
        i = len(self.points)
        self.points.append((position, kp))
        self.viewer.add_ball(f"{self.prefix}_{i}", shown, PICK_SIZE * self.viewer.radius, self.colors[i])
        self.labels.append(self.viewer.widget.add_3d_label(shown, self.names[i]))
        self.shown.append(shown)
        # a pair of points (ex: A and B): once the second is picked, draw a line between the two
        if len(self.points) == 2:
            self.viewer.add_line(f"{self.prefix}_line", self.shown[0], self.shown[1], LINE_COLOR)

    def remove_last(self):
        if len(self.points) == 2:
            self.viewer.widget.scene.remove_geometry(f"{self.prefix}_line") # the line needs both points
        self.shown.pop()
        self.points.pop()
        self.viewer.widget.scene.remove_geometry(f"{self.prefix}_{len(self.points)}")
        self.viewer.widget.remove_3d_label(self.labels.pop())

    def clear(self):
        while self.points:
            self.remove_last()

    def contains(self, position):
        # True if this exact point is already picked
        return any(np.array_equal(p, position) for p, _ in self.points)

    def distance(self):
        # distance between the 2 points (in the cloud's units), or None until both are picked
        if len(self.points) < 2:
            return None
        return float(np.linalg.norm(self.points[0][0] - self.points[1][0]))

    def describe(self, i):
        # text for the panel saying what point i is
        if i >= len(self.points):
            return "not picked yet"
        kp = self.points[i][1]
        return f"keypoint #{kp}" if kp >= 0 else "your own point"

# ----------------------------------------------------------------------------------------------------

class CloudViewer:
    """Window showing a point cloud, plus keypoints as numbered balls, with keyboard navigation.

    pcd / kps are Open3D point clouds in VGGT coordinates (kps is optional).
    Call gui.Application.instance.initialize() before creating one, and .run() after.
    """

    # Wrote ourselves
    def __init__(self, pcd, kps=None, title="VGGT point cloud"):
        self.pcd = pcd
        self.kps = kps
        self.xyz = np.asarray(pcd.points).copy() # (N, 3)
        if kps is not None:
            self.kp_xyz = np.asarray(kps.points).copy()
        else:
            self.kp_xyz = np.zeros((0, 3))

        # flip y and z so the room is right-side up
        self.show_xyz = self.xyz * FLIP
        self.show_kp = self.kp_xyz * FLIP

        # ball size and key step relative to the scene, so they feel the same whatever VGGT's scale is
        lo, hi = np.percentile(self.xyz, [5, 95], axis=0) # lo is ~[xmin, ymin, zmin] and hi is ~[xmax, ymax, zmax]
        self.size = np.linalg.norm(hi - lo) # scene diagonal size
        self.radius = KEYPOINT_SIZE * self.size

        self.window = gui.Application.instance.create_window(title, 1400, 900)
        self.panel = None # side panel: only exists if a subclass calls add_side_panel()
        self.build_scene()
        # need to set a callback because scale_cloud.py has two children in the window!
        self.window.set_on_layout(self.on_layout) # callback runs whenever the window needs to arrange its contents:
                                                  # ex: when it first appears and whenever it's resized
        self.window.add_child(self.widget) # from build_scene

        # the window doesn't draw itself until something happens (mouse move, key press), so it would
        # open as a blank gray screen: keep asking for a redraw for the first 2 seconds
        self.redraw_until = time.time() + 2
        self.window.set_on_tick_event(self.on_tick) # callback runs repeatedly while the app is running, on every pass through the event loop

    def build_scene(self):
        # Starting here: Wrote ourselves
        # create widget + scene, a property of widget
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(self.window.renderer)
        # self.widget.scene.set_background([1, 1, 1, 1])
        self.widget.scene.view.set_post_processing(False) # show the stored colors as they are, otherwise renderer would change it
        self.widget.set_on_key(self.on_key) # callback called on every key press and release

        # build geometry and material and add to the scene
        show = o3d.geometry.PointCloud()
        show.points = o3d.utility.Vector3dVector(self.show_xyz) # use the flipped y, z
        show.colors = self.pcd.colors # reuses the colors from the original point cloud
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit" # creates material that draws each point in its stored color, with no lighting
        mat.point_size = 3 * self.window.scaling # sets each point to 3 pixels, multiplied by the display's scaling factor
        self.widget.scene.add_geometry("cloud", show, mat) # adds the point cloud to the scene under the name "cloud" with that material

        # this keypoint chunk is AI generated
        # keypoints: a numbered ball each, in the colors from keypoints.ply (red if it has none)
        if len(self.show_kp):
            if self.kps.has_colors():
                kp_rgb = np.asarray(self.kps.colors)
            else:
                red = [1.0, 0.0, 0.0]
                kp_rgb = np.tile(red, (len(self.show_kp), 1)) # one red row per keypoint
            for k, (p, c) in enumerate(zip(self.show_kp, kp_rgb)):
                self.add_ball(f"keypoint_{k}", p, self.radius, c)
                self.widget.add_3d_label(p, str(k)) # puts a label showing the keypoint's number at that keypoint's position

        # save the size of the displayed cloud and then point the camera at it
        self.bounds = show.get_axis_aligned_bounding_box()
        self.reset_view()

    # Wrote ourselves
    def add_ball(self, name, center, radius, color):
        # geometry: low-poly sphere built at the origin, then moved to center
        ball = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=10)
        ball.translate(center)
        
        # material: unlit, so the whole ball is exactly `color`
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.base_color = [*color, 1.0]
        
        # add ball to scene
        self.widget.scene.add_geometry(name, ball, mat)

    # Wrote ourselves
    def add_line(self, name, start, end, color):
        # geometry: one straight line from start to end (both in display coords)
        line = o3d.geometry.LineSet()
        line.points = o3d.utility.Vector3dVector(np.array([start, end]))
        line.lines = o3d.utility.Vector2iVector([[0, 1]])

        # material: unlit line, so the whole line is exactly `color`
        mat = rendering.MaterialRecord()
        mat.shader = "unlitLine"
        mat.line_width = 10 * self.window.scaling # in pixels
        mat.base_color = [*color, 1.0]

        # add line to scene
        self.widget.scene.add_geometry(name, line, mat)

    # AI generated: all keyboard related code
    def reset_view(self):
        # puts the camera back at a starting view that shows the whole cloud
        self.widget.setup_camera(60, self.bounds, self.bounds.get_center())

    # Wrote ourselves
    def add_side_panel(self):
        # panel = gui.Vert, a layout widget that hold other widgets and stack them vertically
        # returns em (the font size), which callers use for spacing between their widgets
        em = self.window.theme.font_size
        self.panel = gui.Vert(0.5 * em, gui.Margins(em, em, em, em)) # gui.Vert(gap between children, margins)
        self.window.add_child(self.panel)
        return em

    # AI generated
    def on_layout(self, context):
        r = self.window.content_rect
        if self.panel is None:
            # 3D view always fills the whole window, and it follows when resized
            self.widget.frame = r
        else:
            # 3D view on the left, panel on the right
            width = PANEL_WIDTH * self.window.theme.font_size
            self.widget.frame = gui.Rect(r.x, r.y, r.width - width, r.height)
            self.panel.frame = gui.Rect(r.get_right() - width, r.y, width, r.height)

    # AI generated
    def redraw(self):
        # call after changing what the panel or 3D view shows
        self.window.set_needs_layout() # recompute layout
        self.window.post_redraw() # repaint

    # AI generated
    def on_tick(self):
        # keep forcing redraws until redraw_until, then go idle
        if time.time() > self.redraw_until:
            return False # nothing to redraw
        self.window.set_needs_layout()
        return True # redraw

    # AI generated
    def on_key(self, event):
        if event.type != gui.KeyEvent.Type.DOWN:
            return gui.Widget.EventCallbackResult.IGNORED
        if event.key == gui.KeyName.R:
            self.reset_view()
            self.widget.force_redraw()
            return gui.Widget.EventCallbackResult.CONSUMED
        if event.key not in MOVE_KEYS and event.key not in TURN_KEYS:
            return gui.Widget.EventCallbackResult.IGNORED

        # where the camera is and which way it faces (columns of its pose: right, up, backward, position)
        pose = np.asarray(self.widget.scene.camera.get_model_matrix(), dtype=float)
        right, up, forward, eye = pose[:3, 0], pose[:3, 1], -pose[:3, 2], pose[:3, 3]
        # the point straight ahead that mouse-drag rotation turns around
        ahead = np.linalg.norm(np.asarray(self.widget.center_of_rotation, dtype=float) - eye) or self.size
        center = eye + ahead * forward

        if event.key in MOVE_KEYS:
            f, r, u = MOVE_KEYS[event.key]
            step = MOVE_STEP * self.size * (f * forward + r * right + u * up)
            eye, center = eye + step, center + step
        else:
            # swing the camera around the point it is looking at
            to_right, upward = TURN_KEYS[event.key]
            angle = np.radians(TURN_STEP)
            turn = o3d.geometry.get_rotation_matrix_from_axis_angle((to_right * up - upward * right) * angle)
            eye, up = center + turn @ (eye - center), turn @ up

        self.widget.look_at(center, eye, up)
        self.widget.center_of_rotation = center
        self.widget.force_redraw()
        return gui.Widget.EventCallbackResult.CONSUMED

    # AI generated
    def on_mouse(self, event):
        # shift is reserved for picking, everything else moves the camera as usual
        if not event.is_modifier_down(gui.KeyModifier.SHIFT):
            return gui.Widget.EventCallbackResult.IGNORED
        if event.type == gui.MouseEvent.Type.BUTTON_DOWN and event.is_button_down(gui.MouseButton.LEFT):
            self.pick_at(event.x - self.widget.frame.x, event.y - self.widget.frame.y)
        return gui.Widget.EventCallbackResult.CONSUMED

    # AI generated
    def project(self, points):
        # click gives you a 2D pixel position, but the data is 3D points
        # project converts every 3D point into a pixel position, and then pick_at can check which
        # points landed near the click
        camera = self.widget.scene.camera
        to_clip = camera.get_projection_matrix() @ camera.get_view_matrix()
        clip = np.c_[points, np.ones(len(points))] @ to_clip.T
        depth = clip[:, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            ndc = clip[:, :2] / depth[:, None] # -1..1 across the view, y up
        frame = self.widget.frame
        pixels = np.c_[(ndc[:, 0] + 1) / 2 * frame.width, (1 - ndc[:, 1]) / 2 * frame.height]
        return pixels, depth

    # AI generated
    def pick_at(self, x, y):
        """Pick what is drawn at pixel (x, y) of the 3D view: a keypoint if one is close, else the cloud."""
        slack = CLICK_SLACK * self.window.scaling
        click = np.array([x, y])

        # cloud: of the points drawn near the click, take the front ones, then the closest to the click
        cloud_i = None
        pixels, depth = self.project(self.show_xyz)
        off = np.linalg.norm(pixels - click, axis=1)
        near = np.flatnonzero((depth > 0) & (off <= slack))
        if len(near):
            front = near[depth[near] <= 1.1 * depth[near].min()]
            cloud_i = front[np.argmin(off[front])]

        # keypoints: anywhere on the ball (plus some slack) counts, unless it is hidden behind the cloud
        kp = -1
        if len(self.show_kp):
            pixels, kp_depth = self.project(self.show_kp)
            off = np.linalg.norm(pixels - click, axis=1)
            zoom = abs(self.widget.scene.camera.get_projection_matrix()[1, 1])
            with np.errstate(divide="ignore", invalid="ignore"):
                ball_pixels = self.radius * zoom / kp_depth * self.widget.frame.height / 2
            ok = (kp_depth > 0) & (off <= SNAP_RADIUS * ball_pixels + slack)
            if cloud_i is not None:
                ok &= kp_depth <= 1.1 * depth[cloud_i]
            if ok.any():
                kp = int(np.flatnonzero(ok)[np.argmin(off[ok])])

        self.add_pick(kp, cloud_i)

    def add_pick(self, kp, cloud_i):
        # called for every shift + left click. kp: number of the keypoint clicked, or -1 if none.
        # cloud_i: index of the cloud point clicked (into self.xyz), or None if nothing was there
        pass

    # AI generated
    def pick_position(self, kp, cloud_i):
        # turn what add_pick was given into (position, shown), or (None, None) if nothing was clicked
        # position: the point in the cloud's own coords. shown: display coords, since y and z are flipped
        if kp >= 0:
            return self.kp_xyz[kp], self.show_kp[kp]
        if cloud_i is not None:
            return self.xyz[cloud_i], self.show_xyz[cloud_i]
        return None, None

# ----------------------------------------------------------------------------------------------------

class MeasureViewer(CloudViewer):
    """The viewer plus a panel on the right showing the distance between 2 picked points (--measure).

    scale: multiply distances in the cloud by this to get the distance shown. unit: what to call it.
    """

    # Wrote ourselves
    def __init__(self, pcd, kps=None, scale=1.0, unit="units"):
        super().__init__(pcd, kps, title="Measure the cloud")
        self.scale = scale
        self.unit = unit
        # the 2 points P1 and P2: entries of (3D position, keypoint number or -1)
        self.points = PickedPoints(self, "point", MEASURE_NAMES, [MEASURE_COLOR, MEASURE_COLOR])

        self.widget.set_on_mouse(self.on_mouse) # turn on shift + left click picking (see CloudViewer)
        self.build_panel()
        self.refresh()

    # Wrote ourselves
    def build_panel(self):
        em = self.add_side_panel() # empty self.panel on the right of the 3D view. em = font size

        self.panel.add_child(gui.Label("Measure a distance"))
        self.panel.add_child(gui.Label("Shift + left click 2 points.\n"
                                       "Click on or near a numbered ball\n"
                                       "to use that keypoint.\n"
                                       "A third click starts over.\n\n"
                                       "Move: W/S, A/D, E/Q. Rotate: arrows.\n"
                                       "Reset the view: R.\n"
                                       "(click the 3D view on the left first)"))
        self.panel.add_fixed(em)

        self.point_labels = [gui.Label(""), gui.Label("")]
        for label in self.point_labels:
            self.panel.add_child(label)
        self.distance_label = gui.Label("")
        self.distance_label.text_color = gui.Color(*MEASURE_COLOR)
        self.panel.add_child(self.distance_label)
        self.panel.add_fixed(em)

        self.undo_button = gui.Button("Undo last pick")
        self.undo_button.set_on_clicked(self.undo)
        self.panel.add_child(self.undo_button)
        self.status = gui.Label("")
        self.panel.add_child(self.status)

    # Wrote ourselves
    def distance(self):
        # distance between the 2 picked points in self.unit, or None until both are picked
        d = self.points.distance()
        return None if d is None else d * self.scale

    # Wrote ourselves
    def refresh(self, status=""):
        # update the panel text to match the current picks
        for i, label in enumerate(self.point_labels):
            label.text = f"{MEASURE_NAMES[i]}: {self.points.describe(i)}"
        d = self.distance()
        self.distance_label.text = "Distance: -" if d is None else f"Distance: {d:.3f} {self.unit}"
        self.undo_button.enabled = len(self.points) > 0
        self.status.text = status
        self.redraw()

    # Wrote ourselves
    def add_pick(self, kp, cloud_i):
        # called by CloudViewer for every shift + left click
        position, shown = self.pick_position(kp, cloud_i)
        if position is None:
            return self.refresh("Nothing there. Click on the cloud.")

        if len(self.points) == 2: # a third click starts a new measurement
            self.points.clear()
        if self.points.contains(position):
            return self.refresh(f"That is the same point as {MEASURE_NAMES[0]}. Pick a different one.")

        self.points.add(position, shown, kp)
        if len(self.points) == 2:
            print(f"distance {MEASURE_NAMES[0]} to {MEASURE_NAMES[1]}: {self.distance():.4f} {self.unit}")
        self.refresh()

    # Wrote ourselves
    def undo(self):
        if self.points:
            self.points.remove_last()
            self.refresh()

# ----------------------------------------------------------------------------------------------------

# AI generated
def measuring_setup(ply_path, kp_path, kps):
    """
    Possible outcomes:
    - cloud is *_metric.ply (already in meters)
        -> (1.0, "m")
        keypoints are scaled in place to match, unless they are *_metric.ply too or there are none
        if the keypoints need scaling but there is no measurements.json -> exits with an error
    - any other cloud (VGGT units), with measurements.json
        -> (scale, "m")       distances are multiplied by the scale; keypoints are left alone
    - any other cloud, no measurements.json
        -> (1.0, "units")     no scale, so distances stay in VGGT units; prints a note
    """
    scale_path = os.path.join(os.path.dirname(ply_path), "measurements.json")
    scale = None
    if os.path.exists(scale_path):
        with open(scale_path) as f:
            scale = json.load(f)["scale_m_per_unit"]

    if ply_path.endswith("_metric.ply"):
        if kps is not None and not kp_path.endswith("_metric.ply"):
            if scale is None:
                raise SystemExit(f"{kp_path} is in VGGT units but the cloud is in meters, and there is no "
                                 f"{scale_path} to convert it. Leave the keypoints out, or run scale_cloud.py.")
            kps.points = o3d.utility.Vector3dVector(np.asarray(kps.points) * scale)
        return 1.0, "m"
    if scale is not None:
        return scale, "m"
    print(f"no {scale_path} (run scale_cloud.py to get the scale) -> distances are in VGGT units, not meters")
    return 1.0, "units"

# AI generated
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("ply", help="point cloud to view, ex: scene/output/points.ply")
    p.add_argument("keypoints", nargs="?", help="optional keypoints to overlay, ex: scene/output/keypoints.ply")
    p.add_argument("--measure", action="store_true",
                   help="open a side panel: shift + left click 2 points to see the distance between them")
    return p.parse_args()

# AI generated
def main():
    args = parse_args()

    pcd = o3d.io.read_point_cloud(args.ply)
    print(pcd) # prints how many points were loaded

    kps = None
    if args.keypoints:
        kps = o3d.io.read_point_cloud(args.keypoints)
        print(kps)

    print("Keys: W/S forward/back, A/D left/right, E/Q up/down, arrows rotate, R reset")
    gui.Application.instance.initialize()
    if args.measure:
        scale, unit = measuring_setup(args.ply, args.keypoints, kps)
        MeasureViewer(pcd, kps, scale, unit)
    else:
        CloudViewer(pcd, kps)
    gui.Application.instance.run()   # blocks until the window is closed


if __name__ == "__main__":
    main()
