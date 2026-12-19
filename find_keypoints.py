"""
Find distinct, easy-to-identify 3D points in a VGGT reconstruction (for distance labeling).

Reads the frames.npz written by run_vggt.py, so VGGT doesn't need to rerun.

Usage:
    python find_keypoints.py scene/output
    python find_keypoints.py scene/output --detectors sift corners --top_k 40

Writes, into the same folder:
    keypoints.npz   candidate points + a downsampled cloud (open with label_distances.py)
    keypoints.ply   just the keypoints, colored yellow (weak) -> red (strong), to overlay on points.ply
    
    
Args:
out_dir - folder written by run_vggt.py (contains frames.npz)
--detectors - the detection methods to use
--max_kp - max keypoints per detector per frame
--conf_pct - drop keypoints on pixels below this depth-confidence percentile
--radius_frac - keypoints closer than this (* scene size) in 3D count as the same point
--min_views - min frames a point must be detected in
--nms_frac - min spacing between kept points (* scene size)
--top_k - how many points to keep

"""

import os
import argparse

import cv2
import numpy as np

from scipy.spatial import cKDTree # KD tree help with finding nearby points
from scipy.sparse import coo_matrix # make graph to pass into connected_components
from scipy.sparse.csgraph import connected_components # figure out clusters of detected points -> scored keypoint 

# ----------------------------------------------------------------------------------------------------

# AI Disclosure: AI was used to assist in writing parse_args()

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", help="folder written by run_vggt.py (contains frames.npz)")
    p.add_argument("--detectors", nargs="+", default=["sift", "corners"],
                   choices=["sift", "corners"],
                   help="2D detectors to run on every frame; results are pooled")
    p.add_argument("--max_kp", type=int, default=1000, help="max keypoints per detector per frame")
    p.add_argument("--conf_pct", type=float, default=30,
                   help="drop keypoints on pixels below this depth-confidence percentile")
    p.add_argument("--radius_frac", type=float, default=0.004,
                   help="keypoints closer than this (x scene size) in 3D count as the same point")
    p.add_argument("--min_views", type=int, default=3, help="min frames a point must be detected in")
    p.add_argument("--nms_frac", type=float, default=0.03,
                   help="min spacing between kept points (x scene size)")
    p.add_argument("--top_k", type=int, default=50, help="how many points to keep")
    return p.parse_args()


# ----------------------------------------------------------------------------------------------------
# 2D detectors. Each returns kp (N, 2) pixel coords (x, y) and scores (N,) in [0, 1].

# SIFT blob detection
# returns N keypoints (u,v) pixel coords and N scores for how strong a point response is (higher contrast from surroundings)
def detect_sift(img, max_kp):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kps = cv2.SIFT_create(nfeatures=max_kp).detect(gray, None)
    if not kps:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    
    kp = np.array([k.pt for k in kps], np.float32)
    sc = np.array([k.response for k in kps], np.float32)
    
    return kp, sc / (sc.max() + 1e-8) # scale down to range [0,1]

# AI Disclosure: AI was used to understand the opencv functions involved in detect_corners():
# goodFeaturesToTrack(), cornerSubPix(), and cornerMinEigenVal()

# Shi-Tomasi corner detection (Good Features to Track 1994) 
# returns N keypoints (u,v) pixel coords and N scores for how strong a point response is (higher brightness change in all directions)
def detect_corners(img, max_kp):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=max_kp, qualityLevel=0.01, minDistance=5)
    # pts shape (N, 1, 2)	
    if pts is None:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    
    # max steps 30, tolerance 0.01
    criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 30, 0.01)
    pts = cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1), criteria) # step to exact corner tip
    
    kp = pts.reshape(-1, 2)

    # corner strength = smaller eigenvalue of the local gradient matrix (larger -> stronger corner)
    # using 3x3 window, measure how brightness change, sum into 2x2 matrix, then get eigenvalue
    strength = cv2.cornerMinEigenVal(gray, 3) 
    
    H, W = gray.shape
    # get approx pixels of keypoints
    u = np.clip(np.round(kp[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.round(kp[:, 1]).astype(int), 0, H - 1)
    sc = strength[v, u]
    
    return kp, sc / (sc.max() + 1e-8)

# map str argument to function 
DETECTORS = {
    "sift": detect_sift,
    "corners": detect_corners,
}

# ----------------------------------------------------------------------------------------------------

# detect keypoints across the images and get 3D positions
# return dict of arrays, one entry per keypoint
# xyz: (M, 3), frame: (M,), uv: (M, 2), conf: (M,), det: (M,)
def lift_keypoints(images, points, conf, detectors, max_kp, conf_pct):
    S, H, W = conf.shape
    threshold = np.percentile(conf, conf_pct)
    sorted_conf = np.sort(conf.ravel()) # to turn raw conf into a 0..1 rank

    xyz, frame, uv, c_out, det = [], [], [], [], []
    for i in range(S):
        # for each method of detection we are using: 
        for name in detectors:
            kp, sc = DETECTORS[name](images[i], max_kp)
            if len(kp) == 0:
                continue
            
            u = np.clip(np.round(kp[:, 0]).astype(int), 0, W - 1) # col
            v = np.clip(np.round(kp[:, 1]).astype(int), 0, H - 1) # row
            
            c = conf[i, v, u]
            keep = c >= threshold # only trust if depth confidence satisfies threshold

            # add to arrays
            xyz.append(points[i, v[keep], u[keep]])
            frame.append(np.full(keep.sum(), i))
            uv.append(kp[keep])
            c_out.append(np.searchsorted(sorted_conf, c[keep]) / sorted_conf.size)
            det.append(sc[keep])
            
        print(f"  frame {i + 1}/{S}")

    return dict(
        xyz=np.concatenate(xyz), # 3D position
        frame=np.concatenate(frame), # frame
        uv=np.concatenate(uv), # 2D pixel from frame
        conf=np.concatenate(c_out), # depth confidence
        det=np.concatenate(det) # detector strength, score
    )
    
# return the approximate size of the scene based off of the keypoints
# using middle 90% of keypoints (x,y,z)
def scene_size(xyz):
    lo, hi = np.percentile(xyz, [5, 95], axis=0)
    return float(np.linalg.norm(hi - lo))

# ----------------------------------------------------------------------------------------------------

# Filter the keypoints, keep the best

# link every pair of keypoints closer than eps in 3D
# -> each connected group = one candidate point
# returns group label per keypoint
def group_keypoints(xyz, eps):
    n = len(xyz)
    pairs = cKDTree(xyz).query_pairs(eps, output_type="ndarray") # (P, 2) index pairs
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels

# analyze the clusters of points 
# remove points if in too few frames
# return dict containing 3D positions of kept keypoints along with spread and score
def score_groups(obs, labels, eps, min_views):
    groups = []
    order = np.argsort(labels, kind="stable") # get the indexes of the elements in <labels> once sorted
    
    splits = np.flatnonzero(np.diff(labels[order])) + 1 # get where label changes in labels[order]
    
    for idx in np.split(order, splits): # idx is array of indexes of keypoints in cluster/group 
        n_views = len(np.unique(obs["frame"][idx]))
        
        if n_views < min_views: # drop point if in too few frames
            continue
        
        # median robust against outlier bad depth
        pts = obs["xyz"][idx]
        center = np.median(pts, axis=0)
        
        spread = float(np.median(np.linalg.norm(pts - center, axis=1)))
        
        # average depth confidence and detection scores
        conf = float(obs["conf"][idx].mean())
        det = float(obs["det"][idx].mean())
        
        # more views, confident depth, strong detection, tight 3D agreement -> higher score
        score = conf * np.log1p(n_views) * ((0.5 * det)+0.5) / ( 1 + (spread/eps) )
        """
        intuition of score:
        -- multiplying instead of summing so all factors are able to bring down score if poor
            -- therefore, factors should be within a reasonable range (for example, factor = 0 would bring entire score to 0)
        -- depth confidence: should be main deciding factor of score 
        -- ln(n_views): more views is better but 10 frames vs 11 frames shouldn't be major difference
        -- 0.5*(detection strength)+0.5: keypoint should be distinct but it's more important for the depth to be correct
            -- range [0.5, 1]
        -- 1/(1+(spread/eps)): (spread/eps) measures how much cluster is spread relative to established neighbor radius
            -- higher spread -> lower score
            -- range (0, 1] <- posible for spread > eps since eps is just radius for detecting neighbor and group can exceed eps
        """
        
        groups.append(
            dict(
                center=center, 
                n_views=n_views, 
                spread=spread, 
                score=float(score),
                members=idx
            )
        )
    return groups

# picks the best <top_k> key points, spread out so that distance between points is farther than <min_dist>
def spread_out(groups, min_dist, top_k):
    kept = []
    for g in sorted(groups, key=lambda g: -g["score"]): # start with best scoring keypoint
        if all(np.linalg.norm(g["center"] - k["center"]) > min_dist for k in kept):
            kept.append(g)
            if len(kept) == top_k:
                break
    return kept


# ----------------------------------------------------------------------------------------------------
# AI Disclosure: AI was used to write write_keypoints_ply()

# save keypoints of <xyz> to .ply file
# along with color indicating score
def write_keypoints_ply(path, xyz, scores):
    # yellow (weakest) -> red (strongest)
    s = (scores - scores.min()) / (np.ptp(scores) + 1e-8) if len(scores) else scores
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        
        for (x, y, z), si in zip(xyz, s):
            f.write(f"{x:.5f} {y:.5f} {z:.5f} 255 {int(220 * (1 - si))} 0\n")


# ----------------------------------------------------------------------------------------------------

def main():
    args = parse_args()
    frames = np.load(os.path.join(args.out_dir, "frames.npz"))
    images, points, conf = frames["images"], frames["points"], frames["conf"]
    S = len(images)
    print(f"{S} frames, detectors: {', '.join(args.detectors)}")

    # 1. detect in 2D, look up 3D
    obs = lift_keypoints(images, points, conf, args.detectors, args.max_kp, args.conf_pct)
    size = scene_size(obs["xyz"])
    eps = args.radius_frac * size
    print(f"{len(obs['xyz']):,} keypoints lifted to 3D (scene size {size:.3f} units)")

    # 2. group detections of the same physical spot across frames
    labels = group_keypoints(obs["xyz"], eps)
    groups = score_groups(obs, labels, eps, min_views=min(args.min_views, S))
    print(f"{len(groups):,} points seen in >= {min(args.min_views, S)} frames")

    # 3. keep the best, spaced apart
    kept = spread_out(groups, args.nms_frac * size, args.top_k)
    kp_xyz = np.array([g["center"] for g in kept], np.float32).reshape(-1, 3)
    kp_score = np.array([g["score"] for g in kept], np.float32)

    # save
    npz_path = os.path.join(args.out_dir, "keypoints.npz")
    ply_path = os.path.join(args.out_dir, "keypoints.ply")
    np.savez(npz_path,
             kp_points=kp_xyz, kp_scores=kp_score,
             kp_views=np.array([g["n_views"] for g in kept], np.int32),
             kp_spread=np.array([g["spread"] for g in kept], np.float32),
             
             # which frames/pixels saw each point: (frame, x, y) rows, for showing image crops
             kp_obs=np.array([np.c_[obs["frame"][g["members"]], obs["uv"][g["members"]]]
                              for g in kept] + [None], dtype=object)[:-1])
    write_keypoints_ply(ply_path, kp_xyz, kp_score)

    print(f"kept {len(kept)} keypoints -> {npz_path}, {ply_path}")
    for i, g in enumerate(kept[:10]):
        print(f"  #{i}: views={g['n_views']:2d}  spread={g['spread']:.4f}  score={g['score']:.3f}")


if __name__ == "__main__":
    main()
