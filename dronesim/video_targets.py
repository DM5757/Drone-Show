"""
Video-based target detection and handling.
"""

from __future__ import annotations
import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, Optional

def _binary_silhouette_mask(gray: np.ndarray) -> np.ndarray:
    """
    Threshold so that dark object on light background becomes 1, background 0.
    Uses binary inverse on a blurred grayscale frame.
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = (mask > 0).astype(np.uint8)
    # light cleanup
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask


def _largest_contour(mask: np.ndarray) -> Optional[np.ndarray]:
    """
    Return largest external contour as (M,2) array in pixel coords, or None.
    """
    cnts, _ = cv2.findContours((mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    cnt = cnt.reshape(-1, 2)
    return cnt.astype(np.float64)


def _compute_centroid_moments(mask: np.ndarray) -> tuple[float, float]:
    """
    Compute centroid using image moments (more accurate than mean).
    Returns (cx, cy) in pixel coordinates.
    """
    moments = cv2.moments(mask.astype(np.uint8) * 255)
    if moments["m00"] == 0:
        # Fallback to mean if moments fail
        ys, xs = np.nonzero(mask > 0)
        if len(ys) == 0:
            return (0.0, 0.0)
        return (float(np.mean(xs)), float(np.mean(ys)))
    cx = float(moments["m10"] / moments["m00"])
    cy = float(moments["m01"] / moments["m00"])
    return (cx, cy)


def _sample_filled_mask(mask: np.ndarray, N: int, seed: int) -> np.ndarray:
    """
    Sample N points inside a binary mask (filled silhouette) using Poisson-like spacing.
    Returns (N,2) pixel coordinates relative to mask centroid.
    """
    ys, xs = np.nonzero(mask > 0)
    if len(ys) == 0:
        raise ValueError("Mask has no foreground pixels")
    
    # Compute centroid
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    
    # Get all foreground pixels
    coords = np.stack([xs, ys], axis=1).astype(np.float64)
    
    # Estimate spacing from area
    area = float(len(coords))
    r_est = np.sqrt(area / (N * np.pi))  # approximate spacing
    
    # Greedy Poisson sampling
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(coords))
    kept = []
    r_min_sq = (0.8 * r_est) ** 2  # slightly tighter spacing
    
    for i in idx:
        if len(kept) >= N:
            break
        p = coords[i]
        ok = True
        for q in kept:
            if np.sum((p - q) ** 2) < r_min_sq:
                ok = False
                break
        if ok:
            kept.append(p)
    
    # If we didn't get enough, fill with random samples
    if len(kept) < N:
        remaining = N - len(kept)
        rng2 = np.random.default_rng(seed + 1000)
        extra_idx = rng2.choice(len(coords), size=remaining, replace=False)
        kept.extend(coords[extra_idx].tolist())
    
    pts = np.array(kept[:N], dtype=np.float64)
    
    # Return relative to centroid
    pts_rel = pts - np.array([cx, cy], dtype=np.float64)
    return pts_rel, (cx, cy)


def _sample_contour_evenly(cnt: np.ndarray, N: int) -> np.ndarray:
    """
    Sample N points evenly along a single closed contour using arc-length.
    Deterministic and ordered by arc-length so index i tracks a fixed fraction
    of the perimeter across frames.
    """
    if cnt.shape[0] < 2:
        return np.repeat(cnt, N, axis=0)

    pts = cnt.astype(np.float64)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    # close contour
    last_diff = pts[0] - pts[-1]
    last_len = float(np.linalg.norm(last_diff))
    seg_lens = np.concatenate([seg_lens, np.array([last_len], dtype=np.float64)])

    cum = np.concatenate([np.array([0.0], dtype=np.float64), np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total <= 0.0:
        return np.repeat(pts[:1], N, axis=0)

    s_samples = (np.arange(N, dtype=np.float64) + 0.5) / N * total
    out = np.zeros((N, 2), dtype=np.float64)

    for i, s in enumerate(s_samples):
        # find segment index
        j = int(np.searchsorted(cum, s, side="right") - 1)
        if j >= len(seg_lens):
            j = len(seg_lens) - 1
        if j == len(pts) - 1:
            p0 = pts[j]
            p1 = pts[0]
        else:
            p0 = pts[j]
            p1 = pts[j + 1]
        seg_len = seg_lens[j] if seg_lens[j] > 1e-9 else 1.0
        alpha = (s - cum[j]) / seg_len
        alpha = float(np.clip(alpha, 0.0, 1.0))
        out[i] = (1.0 - alpha) * p0 + alpha * p1

    return out


def _bilinear_sample_flow(flow: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """
    flow: (H,W,2) in pixels/frame
    pts_xy: (N,2) float pixel coords (x,y)
    returns (N,2) flow vectors at pts
    """
    H, W = flow.shape[:2]
    x = np.clip(pts_xy[:, 0], 0, W - 2)
    y = np.clip(pts_xy[:, 1], 0, H - 2)

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    dx = x - x0
    dy = y - y0

    f00 = flow[y0, x0]
    f10 = flow[y0, x0 + 1]
    f01 = flow[y0 + 1, x0]
    f11 = flow[y0 + 1, x0 + 1]

    f0 = f00 * (1 - dx)[:, None] + f10 * dx[:, None]
    f1 = f01 * (1 - dx)[:, None] + f11 * dx[:, None]
    f = f0 * (1 - dy)[:, None] + f1 * dy[:, None]
    return f


def extract_video_silhouette_targets(
    video_path: Path,
    N: int,
    seed: int,
    world_width: float,
    world_height: float,
    max_frames: Optional[int] = None,
    progress_every: int = 0,
    extract_stride: int = 1,
    mode: str = "filled_centroid",
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """
    Returns:
      targets_xyz: (F, N, 3) silhouette points in world coords, z=0
      targets_vxyz: (F, N, 3) target velocities (finite differences), z=0
      fps: float
      mapping_scale: float (uniform scale used for pixel->world conversion)
      derived_world_height: float (scale * frame_height, for params.json)
      chosen_r_min: float (estimated spacing from silhouette density, for safety)
    Approach:
      - mode="contour": Sample N points evenly along contour boundary (1D).
      - mode="filled": Sample N points inside silhouette (2D), track by centroid translation.
      - Map all frames into world coordinates using a UNIFORM scale based on frame width,
        preserving aspect ratio so circles stay circles.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(fps) if fps and fps > 1e-6 else 30.0

    # Get frame dimensions from first frame
    ok, frame0 = cap.read()
    if not ok:
        raise ValueError("Video has no frames")
    frame_height, frame_width = frame0.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind to start

    # Uniform scale: world_width / frame_width (preserves aspect ratio)
    mapping_scale = world_width / float(frame_width)
    derived_world_height = mapping_scale * float(frame_height)

    masks: list[np.ndarray] = []
    centroids: list[tuple[float, float]] = []

    frame_idx = 0
    used_frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if extract_stride > 1 and (frame_idx % int(extract_stride) != 0):
            frame_idx += 1
            continue
        if max_frames is not None and max_frames > 0 and used_frames >= max_frames:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = _binary_silhouette_mask(gray)
        
        # Compute centroid
        ys, xs = np.nonzero(mask > 0)
        if len(ys) == 0:
            frame_idx += 1
            continue
        
        cx = float(np.mean(xs))
        cy = float(np.mean(ys))
        masks.append(mask)
        centroids.append((cx, cy))
        used_frames += 1
        frame_idx += 1

        if progress_every and (used_frames % int(progress_every) == 0):
            print(f"[Task3] Extracting silhouette: kept {used_frames} frames")

    cap.release()

    if not masks:
        raise ValueError("No valid silhouette masks found in video")

    # Map pixel coords to world using uniform scale, centered at frame center
    center_x = float(frame_width) / 2.0
    center_y = float(frame_height) / 2.0

    pts_world_frames = []
    centroids_world: list[tuple[float, float]] = []
    
    if mode == "filled_centroid":
        # Use image moments for accurate centroid, sample once on frame 0, track by pure translation
        cx0, cy0 = _compute_centroid_moments(masks[0])
        pts_rel_px, _ = _sample_filled_mask(masks[0], N=N, seed=seed)
        
        # Estimate safety spacing from first frame mask area
        area_px = float(np.sum(masks[0] > 0))
        area_world = area_px * (mapping_scale ** 2)
        r_est = 0.9 * np.sqrt(area_world / (N * np.pi))
        chosen_r_min = float(np.clip(r_est, 0.03, 0.12))
        
        # Compute centroids for all frames using moments
        centroids_moments = []
        for mask in masks:
            cx_k, cy_k = _compute_centroid_moments(mask)
            centroids_moments.append((cx_k, cy_k))
            # Convert centroid to world coords
            cx_world = (cx_k - center_x) * mapping_scale
            cy_world = (center_y - cy_k) * mapping_scale
            centroids_world.append((cx_world, cy_world))
        
        # Generate targets: same relative offsets, translated by centroid
        for (cx_k, cy_k) in centroids_moments:
            pts_px = pts_rel_px + np.array([cx_k, cy_k], dtype=np.float64)
            u = pts_px[:, 0]
            v = pts_px[:, 1]
            x_world = (u - center_x) * mapping_scale
            y_world = (center_y - v) * mapping_scale
            pts_xy_world = np.stack([x_world, y_world], axis=1)
            pts_xyz = np.hstack([pts_xy_world, np.zeros((N, 1), dtype=np.float64)])
            pts_world_frames.append(pts_xyz)
    
    elif mode == "filled":
        # Sample points relative to first frame centroid, then translate by centroid movement
        pts_rel_px, (cx0, cy0) = _sample_filled_mask(masks[0], N=N, seed=seed)
        
        # Estimate safety spacing from first frame mask area
        area_px = float(np.sum(masks[0] > 0))
        area_world = area_px * (mapping_scale ** 2)
        r_est = 0.9 * np.sqrt(area_world / (N * np.pi))
        chosen_r_min = float(np.clip(r_est, 0.03, 0.12))
        
        for k, (cx_k, cy_k) in enumerate(centroids):
            # Translate relative points by centroid movement
            pts_px = pts_rel_px + np.array([cx_k, cy_k], dtype=np.float64)
            # Map to world coords
            u = pts_px[:, 0]
            v = pts_px[:, 1]
            x_world = (u - center_x) * mapping_scale
            y_world = (center_y - v) * mapping_scale  # invert y for display
            pts_xy_world = np.stack([x_world, y_world], axis=1)
            pts_xyz = np.hstack([pts_xy_world, np.zeros((N, 1), dtype=np.float64)])
            pts_world_frames.append(pts_xyz)
    else:  # contour mode
        # Use contour sampling as before
        contours = []
        for mask in masks:
            cnt = _largest_contour(mask)
            if cnt is not None:
                contours.append(cnt)
        
        if not contours:
            raise ValueError("No valid contours found in video")
        
        # Estimate spacing from contour length (rough)
        cnt0 = contours[0]
        perim = float(np.sum(np.linalg.norm(np.diff(cnt0, axis=0, prepend=cnt0[[-1]]), axis=1)))
        r_est = perim * mapping_scale / (N * 2.0)  # approximate spacing
        chosen_r_min = float(np.clip(r_est, 0.03, 0.12))
        
        for cnt in contours:
            pts_px = _sample_contour_evenly(cnt, N=N)
            u = pts_px[:, 0]
            v = pts_px[:, 1]
            x_world = (u - center_x) * mapping_scale
            y_world = (center_y - v) * mapping_scale
            pts_xy_world = np.stack([x_world, y_world], axis=1)
            pts_xyz = np.hstack([pts_xy_world, np.zeros((N, 1), dtype=np.float64)])
            pts_world_frames.append(pts_xyz)

    targets_xyz = np.stack(pts_world_frames, axis=0)  # (F,N,3)

    # target velocities by finite difference in world coords (per frame)
    dt = 1.0 / fps
    F = targets_xyz.shape[0]
    v = np.zeros_like(targets_xyz)
    
    if mode == "filled_centroid" and len(centroids_world) > 1:
        # For centroid mode: velocities come from centroid motion (same for all points)
        # This gives perfect feedforward for kv term
        centroids_world_arr = np.array(centroids_world, dtype=np.float64)  # (F,2)
        v_centroid = np.zeros((F, 2), dtype=np.float64)
        v_centroid[1:] = (centroids_world_arr[1:] - centroids_world_arr[:-1]) / dt
        v_centroid[0] = v_centroid[1] if F > 1 else 0.0
        # Broadcast centroid velocity to all N points
        for k in range(F):
            v[k, :, 0] = v_centroid[k, 0]  # vx same for all
            v[k, :, 1] = v_centroid[k, 1]  # vy same for all
            v[k, :, 2] = 0.0  # vz = 0
    elif F > 1:
        # Standard: velocities from target position differences
        v[1:] = (targets_xyz[1:] - targets_xyz[:-1]) / dt
        v[0] = v[1]
    else:
        v[0] = 0.0

    return targets_xyz, v, fps, mapping_scale, derived_world_height, chosen_r_min

