# Object Placement from VGGT 3D Reconstructions with Keypoint-Assisted Scaling and Floor Leveling via Interactive GUI

### Setup

Creating the virtual environment:
```
conda create -n vggt python=3.11 -y
conda activate vggt
pip install torch torchvision scipy
pip install git+https://github.com/facebookresearch/vggt.git

// for viewing the 3d point map
pip install open3d
```

Install the following:
```
// for viewing the 3d point map
brew install libusb
```

### Running the files

To run the files:
1. Drop your `room.mov` file alongside the scripts. Run `rm -r scene/images` if reusing same folder from prev run
2. Run `python extract_frames.py room.mov scene/images --num 20` to convert video into frames
3. Run `python run_vggt.py scene/images --out scene/output` to run VGGT
4. To view the 3d reconstruction and interact with it: `python view_ply.py scene/output/points.ply`
5. Run `python find_keypoints.py scene/output` to find keypoints. View them on the cloud with `python view_ply.py scene/output/points.ply scene/output/keypoints.ply`
6. Run `python scale_cloud.py scene/output` to scale the cloud to meters (see "Scaling the cloud" below)
7. Run `python view_ply.py scene/output/points_metric.ply scene/output/keypoints.ply --measure` to view the scaled cloud and measure real distances in it (see "Measuring distances" below)
8. Run `python make_topdown.py scene/output` to pick the floor (shift + left click 3 floor points) and make the top-down map. This also writes the leveled cloud `points_leveled.ply` and camera positions `centers_leveled.npy`
9. Run `python fit_box.py scene/output --box 0.6 0.4 0.5` to find where a box of that width, depth and height (meters) fits on the floor (see "Fitting a box" below)

Steps 1-5 can be run in one go with `./run.sh <video file> <num frames>` (run `chmod +x run.sh` first).

### Viewer controls

These work in both `view_ply.py` and `scale_cloud.py`:

| Input | Action |
|---|---|
| drag / scroll | rotate / zoom |
| ctrl + drag | pan |
| `W` / `S` | move forward / back |
| `A` / `D` | move left / right |
| `E` / `Q` | move up / down |
| arrow keys | rotate the view |
| `R` | reset the view |

If the keys do nothing, click the 3D view once first. Keypoints show up as numbered balls, colored yellow (weak) to red (strong).

### Scaling the cloud

`scale_cloud.py` opens the viewer with a panel on the right. The scale comes from one or more measurements, each a pair of points whose real distance you know:

1. **Pick 2 points** with shift + left click. Clicking on or near a keypoint ball uses that keypoint; clicking anywhere else on the cloud uses your own point. The picks are marked A and B.
2. **Type the real distance** between them, in meters, and press **Add measurement**. The pair is added to the list and drawn as a numbered line, and A and B are cleared for the next pair.
3. **Repeat** for as many pairs as you like. Each pair gives its own scale (real distance / cloud distance), and the scale used is the **median** of them, so one bad measurement doesn't spoil it. The panel shows the scale and roughly how big the cloud is in meters at that scale.
4. Press **Save**, then close the window. Nothing is written before that.

Checking the measurements:

- A pair marked with `!` in the list is more than 10% away from the median. Click it in the list and press "Remove selected measurement" to drop it. This needs at least 3 measurements to single one out; with 2 that disagree, the panel says so.
- Once there is a scale, picking 2 points also shows "At the current scale: ... m", the distance the scale predicts between them. Compare it with a distance you measured, without adding it.

"Undo last pick" removes the last of the points being picked (B, then A).

To continue from an earlier session, run `python scale_cloud.py scene/output --load`. It starts with the measurements saved in `measurements.json`, so you can add, remove and save again. It stops with an error if the keypoints have changed since that save (for example after rerunning `run.sh`); run without `--load` then. If nothing has been saved yet, it starts empty, as without `--load`.

Saving writes these into `scene/output`:

| File | Contents |
|---|---|
| `points_metric.ply` | point cloud in meters |
| `cameras_metric.npz` | cameras in meters |
| `measurements.json` | the scale factor, plus every pair it came from: keypoint numbers (-1 = your own point), 3D positions, real distance and cloud distance |

For a more reliable scale, pick points that are far apart, prefer keypoints over your own points, and spread the pairs across different parts and directions of the room.

### Measuring distances

Adding `--measure` to `view_ply.py` opens a panel on the right for measuring. The scaled cloud (`points_metric.ply`) looks the same as before scaling, since scaling only changes the units; what is new is that distances are in meters.

Shift + left click 2 points (on or near a keypoint ball, or anywhere on the cloud) and the panel shows the distance between them. A third click starts a new measurement, and "Undo last pick" removes the last point. Nothing is written.

Distances are in meters when the folder has been through `scale_cloud.py` (it reads the scale from `measurements.json`, which is also how `keypoints.ply` gets lined up with the scaled cloud). Without that, `--measure` still works but shows distances in VGGT units.

### Fitting a box

`fit_box.py` answers "where on the floor does a box of this size fit?". It needs the cloud in meters (`scale_cloud.py`, saved) and leveled (`make_topdown.py`), in that order.

```
python fit_box.py scene/output --box 0.6 0.4 0.5     # width depth height, in meters
```

It prints whether the box fits and how much floor it fits on, and writes `scene/output/fit_<W>x<D>x<H>.png`, a top-down map:

| Color | Meaning |
|---|---|
| photo colors | what is there, seen from above |
| white | never seen by the camera |
| light blue | floor the camera did not see but that is assumed free: no obstacle there, and surrounded by seen free floor. Usually the floor under the person filming |
| green | places the CENTER of the box can go (at some rotation), on floor that was seen |
| yellow | places the center can go only if the light blue floor really is free |
| orange line | camera path |

How it decides:

1. The floor is cut into 2 cm cells.
2. A cell is free if floor was seen there and nothing sits above it between 5 cm and the box height. Things higher than the box (a tabletop) don't block it. Cells with no floor points but also no obstacle are "weak". Like hysteresis in Canny edge detection, a patch of weak cells is assumed free only if it is surrounded by seen free floor (at least 80% of its edge touches it), which is usually the floor under the person filming. Assumed cells are drawn light blue. Other weak patches, like unseen floor next to furniture or outside the room, count as not free.
3. The box footprint is tried at every position and every 15 degrees of rotation. A position is valid only if every cell under the box is free.

The floor from `make_topdown.py` comes from 3 clicks, so it can be a few cm off. `fit_box.py` re-fits the floor to all the points near it first and prints the correction ("floor correction: tilt ... deg, offset ... cm"). A large correction (several degrees) means the floor picks were bad: pick them again.

Useful flags: `--cell` (cell size), `--floor_tol` (how close to the floor counts as floor, default 3 cm), `--min_obstacle` (lowest thing that blocks the box, default 5 cm), `--angle_step` (rotation step), `--view_top` (the picture only shows points below this height, default 1.8 m, so the ceiling is hidden).
