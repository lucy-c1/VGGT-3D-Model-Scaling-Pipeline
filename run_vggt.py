"""Run VGGT on a folder of images and save a colored point cloud + camera poses.

Usage:
    python run_vggt.py scene/images --out scene/output
"""

# ----------------------------------------------------------------------------------------------------

import os
import argparse
import glob

import numpy as np
import torch

from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


# ----------------------------------------------------------------------------------------------------

# AI generated
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("image_dir")
    p.add_argument("--out", default="output")
    p.add_argument("--conf_pct", type=float, default=50,
                   help="drop points below this confidence percentile (higher = cleaner, sparser)")
    p.add_argument("--max_points", type=int, default=300_000)
    return p.parse_args()

# Wrote ourselves
def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available(): 
        return torch.device('mps') # Mac Silicon GPU
    return torch.device('cpu') 

# Wrote ourselves
def load_model(device):
    """First call downloads ~5 GB of weights to ~/.cache/huggingface."""
    model = VGGT.from_pretrained("facebook/VGGT-1B") # build network + load trained weights
    model = model.to(device)
    model.eval() # evaluation mode
    return model

# AI generated
def load_images(image_dir, device):
    jpgs = glob.glob(os.path.join(image_dir, "*.jpg")) # all .jpg files in the folder
    pngs = glob.glob(os.path.join(image_dir, "*.png")) # all .png files in the folder
    paths = sorted(jpgs + pngs) # combine, sort by filename
    
    if not paths:
        raise SystemExit(f"No images found in {image_dir}")
    
    images = load_and_preprocess_images(paths) # read + resize -> one tensor
    images = images.to(device)
    return images, paths


# ----------------------------------------------------------------------------------------------------

# Wrote ourselves
def run_inference(model, images):
    """Run VGGT on a set of frames from one scene.

    Input:
        images: float tensor (S, 3, H, W), RGB values in [0, 1], preprocessed by load_and_preprocess_images
            S = number of frames (first frame is the reference/world origin)
            W = 518, H = multiple of 14

    Output: dict of tensors (leading 1 = batch dim, one scene)
        pose_enc           (1, S, 9)        camera intrinsics and extrinsics
                                            per-frame camera: translation (3),
                                            rotation quaternion (4), FoV h/w (2);
                                            decode with pose_encoding_to_extri_intri
        depth              (1, S, H, W, 1)  depth map
                                            per-pixel distance from camera
        depth_conf         (1, S, H, W)     confidence of depth, higher = more reliable
        world_points       (1, S, H, W, 3)  point map
                                            per-pixel (x, y, z) in first camera's frame
        world_points_conf  (1, S, H, W)     confidence of world_points
        images             (1, S, 3, H, W)  input images, passed through

    All depth map distances are in an unknown scale (not meters)!
    """
    with torch.no_grad(): # don't track gradients, not training
        return model(images) # forward pass: images -> 3D predictions

# ----------------------------------------------------------------------------------------------------

# Wrote ourselves
def get_cameras(pred, image_hw):
    """Decode VGGT's pose encoding into camera matrices and positions.

    S = number of frames.

    Returns:
        extrinsic: (S, 3, 4)  world -> camera [R | t]
        intrinsic: (S, 3, 3)  K (focal lengths fx, fy and principal point cx, cy, in pixels)
        centers:   (S, 3)     camera positions in world coords (frame 0 ≈ origin)
    """
    # decode the pose_enc output (9 numbers per frame) into standard camera matrices
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], image_hw)
    
    # drop batch dim and do conversion
    extrinsic = extrinsic.squeeze(0).float().cpu().numpy() # (S, 3, 4)
    intrinsic = intrinsic.squeeze(0).float().cpu().numpy() # (S, 3, 3)
    
    # split each extrinsic [R | t] into rotation and translation
    R = extrinsic[:, :, :3] # (S, 3, 3): all frames, all rows, columns 0,1,2
    t = extrinsic[:, :, 3] # (S, 3): all frames, all rows, column 3 only
    
    # p = R P + t, where P is in world coord and p is in camera coord
    # for centers, camera coord p = 0, world coord p = C
    # 0 = R C + t
    # C = -R^T t
    centers = [] # will hold one (3,) vector per frame, in world coords
    num_frames = len(R)

    for i in range(num_frames):
        R_i = R[i] # (3, 3) rotation for frame s
        t_i = t[i] # (3,)   translation for frame s

        R_i_T = R_i.T # R^t = R^-1
        C_i = -R_i_T @ t_i

        centers.append(C_i)

    centers = np.array(centers) # one center per frame
    return extrinsic, intrinsic, centers

# Wrote ourselves
def get_point_cloud(pred, images, extrinsic, intrinsic, conf_pct, max_points):
    """Unproject depth to 3D (usually cleaner than world_points), filter by confidence."""
    # apparently according to paper in the intro, point maps from depth map + camera params
    # obtains better accuracy than using world_points directly
    # https://arxiv.org/html/2503.11651v1
    depth = pred["depth"].squeeze(0).float().cpu().numpy() # (S, H, W, 1)
    conf = pred["depth_conf"].squeeze(0).float().cpu().numpy() # (S, H, W)
    points = unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)  # (S, H, W, 3)
    
    # if want to try world points instead, uncomment the following 2 lines and comment the top 3
    # points = pred["world_points"].squeeze(0).float().cpu().numpy() # (S, H, W, 3)
    # conf   = pred["world_points_conf"].squeeze(0).float().cpu().numpy() # (S, H, W)
    colors = images.permute(0, 2, 3, 1).float().cpu().numpy() # (S, H, W, 3)

    # find conf value that conf_pct% of pixels fall below
    # conf_pct = percentage of the least-confident pixels gets thrown away
    threshold = np.percentile(conf, conf_pct) # single num
    mask = conf >= threshold # true where the pixel is confident enough, (S, H, W) of True/False
    xyz, rgb = points[mask], colors[mask]
    
    # if too many points, randomly pick max_points of them
    if len(xyz) > max_points:
        keep = np.random.choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[keep], rgb[keep]
        
    return xyz, rgb

# Wrote ourselves
def add_camera_markers(xyz, rgb, centers):
    """Adds the camera positions to the point cloud as red points, so the path the filmer
    walked is visible.
    """
    # centers = camera positions
    red = np.tile([[1.0, 0.0, 0.0]], (len(centers), 1))
    return np.concatenate([xyz, centers]), np.concatenate([rgb, red])


# ----------------------------------------------------------------------------------------------------

# AI generated
def write_ply(path, xyz, rgb):
    """Saves the point cloud in a format 3D viewers can open."""
    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(xyz, rgb):
            f.write(f"{x:.5f} {y:.5f} {z:.5f} {r} {g} {b}\n")


# AI generated
def save_cameras(path, extrinsic, intrinsic, centers):
    """Saves camera data to a .npz file so later steps can reuse it without rerunning VGGT.

    Load with: cams = np.load(path); cams["extrinsic"], cams["intrinsic"], cams["centers"]
    """
    np.savez(path, extrinsic=extrinsic, intrinsic=intrinsic, centers=centers)

# AI generated
# save information about the predicted 3D point for each pixel, confidence, and image matrices as .npz file
def save_frames(path, prediction, images, extrinsic, intrinsic):
    depth = prediction["depth"].squeeze(0).float().cpu().numpy()      # (S, H, W, 1)
    conf = prediction["depth_conf"].squeeze(0).float().cpu().numpy()  # (S, H, W)
    
    # points[i, v, u] = (x,y,z) of frame/image i, pixel (u,v)
    points = unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)  # (S, H, W, 3)
    
    # save to later get keypoints from
    imgs = (images.permute(0, 2, 3, 1).float().cpu().numpy() * 255).astype(np.uint8)  # (S, H, W, 3)
    np.savez(path, images=imgs, points=points.astype(np.float32), conf=conf)

# ----------------------------------------------------------------------------------------------------

def main():
    # code starting here: wrote ourselves
    # setup
    args = parse_args()
    os.makedirs(args.out, exist_ok=True) # create the output folder
    
    device = pick_device()
    print("device:", device)
    
    # load model + images
    model = load_model(device)
    images, paths = load_images(args.image_dir, device)
    print(f"{len(paths)} images")

    # run VGGT
    pred = run_inference(model, images)

    # post-process
    # camera intrinsics + extrinsics + positions
    extrinsic, intrinsic, centers = get_cameras(pred, images.shape[-2:])
    # thresholded 3D points + colors
    xyz, rgb = get_point_cloud(pred, images, extrinsic, intrinsic,
                               args.conf_pct, args.max_points)
    # add red dots for where the cameras are
    xyz, rgb = add_camera_markers(xyz, rgb, centers)


    # code starting here: AI generated
    # save on disk
    ply_path = os.path.join(args.out, "points.ply")
    cam_path = os.path.join(args.out, "cameras.npz")
    write_ply(ply_path, xyz, rgb)
    save_cameras(cam_path, extrinsic, intrinsic, centers)
    
    frames_path = os.path.join(args.out, "frames.npz")
    save_frames(frames_path, pred, images, extrinsic, intrinsic)

    print(f"wrote {len(xyz):,} points -> {ply_path}")
    print(f"wrote camera poses -> {cam_path}")
    print("camera centers (arbitrary scale, first frame = origin):")
    print(np.round(centers, 3))
    
    print(f"wrote per-frame images/points/conf -> {frames_path}")


if __name__ == "__main__":
    main()
