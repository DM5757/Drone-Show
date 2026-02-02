"""
Image-based target detection and handling.
"""

from __future__ import annotations
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from typing import Optional

from .utils import normalize_points_to_world, set_seed


def _choose_ink_mask_from_otsu(th: np.ndarray) -> np.ndarray:
    """
    Otsu output th is 0/255. We don't assume polarity.
    We choose the candidate that yields a reasonable 'ink' area fraction.
    """
    cand_dark = (th == 0).astype(np.uint8)
    cand_light = (th == 255).astype(np.uint8)

    def score(c: np.ndarray) -> float:
        frac = float(c.mean())  # fraction of foreground pixels
        target = 0.06
        penalty = abs(frac - target)
        # Heavily penalize if almost empty or almost full (background picked)
        if frac < 0.002:
            penalty += 2.0
        if frac > 0.35:
            penalty += 2.0
        return penalty

    return cand_dark if score(cand_dark) <= score(cand_light) else cand_light


def _crop_to_mask(img: np.ndarray, mask: np.ndarray, pad: int = 10) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(mask > 0)
    if xs.size == 0:
        return img, mask
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    y0 = max(0, y0 - pad); y1 = min(mask.shape[0] - 1, y1 + pad)
    x0 = max(0, x0 - pad); x1 = min(mask.shape[1] - 1, x1 + pad)
    return img[y0:y1+1, x0:x1+1], mask[y0:y1+1, x0:x1+1]


def _outline(mask: np.ndarray) -> np.ndarray:
    k = np.ones((3, 3), np.uint8)
    out = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, k)
    return (out > 0).astype(np.uint8)


def _keep_large_components(mask: np.ndarray, min_area: int = 50) -> np.ndarray:
    """
    Keep ALL connected components whose area >= min_area.
    This avoids dropping letters when the word has multiple disconnected components.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask

    keep = np.zeros_like(mask, dtype=np.uint8)
    for lab in range(1, num_labels):  # skip background 0
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area >= min_area:
            keep[labels == lab] = 1
    return keep


def _skeletonize(mask: np.ndarray) -> np.ndarray:
    """
    Prefer skeletonization if available. If not, fallback to edge detection.
    """
    try:
        from skimage.morphology import skeletonize  # optional dependency
        sk = skeletonize(mask > 0)
        return sk.astype(np.uint8)
    except Exception:
        edges = cv2.Canny(mask.astype(np.uint8) * 255, 80, 180)
        return (edges > 0).astype(np.uint8)


def points_from_binary(
    binary: np.ndarray,
    N: int,
    seed: int = 0,
    ensure_component_coverage: bool = False,
    min_points_per_component: int = 0,
    min_component_area_px: int = 0,
) -> np.ndarray:
    """
    binary: (H,W) 0/1
    Returns (N,2) points in (x,y) pixel coordinates.

    If ensure_component_coverage is True and min_points_per_component>0,
    attempts to allocate at least min_points_per_component samples to each
    connected component (by area), while keeping the total exactly N.
    """
    import cv2

    mask = (binary > 0).astype(np.uint8)
    ys_all, xs_all = np.nonzero(mask)
    coords_all = np.stack([xs_all, ys_all], axis=1)
    if coords_all.shape[0] < N:
        raise ValueError(
            f"Not enough pixels to sample {N} points (have {coords_all.shape[0]}). "
            f"Use smaller N or provide a thicker/clearer image."
        )

    # Fast path: original behavior for Task1 (no component coverage requested)
    if not ensure_component_coverage or min_points_per_component <= 0:
        rng = np.random.default_rng(seed)
        idx = rng.choice(coords_all.shape[0], size=N, replace=False)
        return coords_all[idx].astype(np.float64)

    # Component-aware sampling for Task2
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        # Only background or a single component
        rng = np.random.default_rng(seed)
        idx = rng.choice(coords_all.shape[0], size=N, replace=False)
        return coords_all[idx].astype(np.float64)

    # Build per-component pixel lists
    comp_ids = list(range(1, num_labels))  # skip background 0
    areas = {cid: int(stats[cid, cv2.CC_STAT_AREA]) for cid in comp_ids}

    # Optionally drop very small components (min_component_area_px > 0)
    valid_comp_ids = [
        cid for cid in comp_ids if (areas[cid] >= min_component_area_px)
    ]
    if not valid_comp_ids:
        # Fall back to original uniform sampling if everything is too small
        rng = np.random.default_rng(seed)
        idx = rng.choice(coords_all.shape[0], size=N, replace=False)
        return coords_all[idx].astype(np.float64)

    # Map each coordinate to its component label
    comp_labels_for_all = labels[ys_all, xs_all]
    comp_to_indices: dict[int, list[int]] = {cid: [] for cid in valid_comp_ids}
    for idx_coord, cid in enumerate(comp_labels_for_all):
        if cid in comp_to_indices:
            comp_to_indices[cid].append(idx_coord)

    # Compute area-based shares and enforce minimum per component
    total_area = float(sum(areas[cid] for cid in valid_comp_ids))
    rng = np.random.default_rng(seed)

    # Initial allocation
    n_per_comp: dict[int, int] = {}
    min_floor = int(min_points_per_component)
    for cid in valid_comp_ids:
        w = areas[cid] / total_area if total_area > 0 else 1.0 / len(valid_comp_ids)
        n = int(round(w * N))
        n_per_comp[cid] = max(min_floor, n)

    # Adjust to ensure sum exactly N
    total_assigned = sum(n_per_comp.values())
    # If too many, reduce counts from largest components (by area)
    if total_assigned > N:
        surplus = total_assigned - N
        for cid in sorted(valid_comp_ids, key=lambda c: areas[c], reverse=True):
            if surplus <= 0:
                break
            can_reduce = n_per_comp[cid] - min_floor
            if can_reduce <= 0:
                continue
            delta = min(can_reduce, surplus)
            n_per_comp[cid] -= delta
            surplus -= delta
    # If too few, add to largest components
    elif total_assigned < N:
        deficit = N - total_assigned
        for cid in sorted(valid_comp_ids, key=lambda c: areas[c], reverse=True):
            if deficit <= 0:
                break
            n_per_comp[cid] += 1
            deficit -= 1

    # Final safety: ensure we don't ask for more points than available in a component
    for cid in valid_comp_ids:
        max_available = len(comp_to_indices[cid])
        if max_available == 0:
            n_per_comp[cid] = 0
        else:
            n_per_comp[cid] = min(n_per_comp[cid], max_available)

    # If after limiting by availability we lost too many, fall back to uniform
    total_assigned = sum(n_per_comp.values())
    if total_assigned < N // 2:
        rng = np.random.default_rng(seed)
        idx = rng.choice(coords_all.shape[0], size=N, replace=False)
        return coords_all[idx].astype(np.float64)

    # Sample within each component
    selected_indices: list[int] = []
    for cid in valid_comp_ids:
        k = n_per_comp[cid]
        if k <= 0:
            continue
        pool = comp_to_indices[cid]
        if k > 0 and pool:
            chosen = rng.choice(len(pool), size=k, replace=False)
            for local_idx in chosen:
                selected_indices.append(pool[local_idx])

    # If we have more than N due to rounding, trim randomly
    if len(selected_indices) > N:
        chosen = rng.choice(len(selected_indices), size=N, replace=False)
        selected_indices = [selected_indices[i] for i in chosen]
    # If fewer than N, top up uniformly from remaining pixels
    elif len(selected_indices) < N:
        remaining_mask = np.ones(coords_all.shape[0], dtype=bool)
        remaining_mask[selected_indices] = False
        remaining_indices = np.nonzero(remaining_mask)[0]
        extra_needed = N - len(selected_indices)
        if remaining_indices.size >= extra_needed:
            extra = rng.choice(remaining_indices, size=extra_needed, replace=False)
            selected_indices.extend(extra.tolist())

    coords = coords_all[selected_indices]
    return coords.astype(np.float64)


def extract_points_from_image(
    image_path: Path,
    N: int,
    seed: int,
    method: str = "skeleton",
    invert: bool = False,
    world_width: float = 8.0,
    world_height: float = 3.0,
    *,
    min_component_area_px: int = 20,
    ensure_component_coverage: bool = False,
    min_points_per_component: int = 0,
    debug_prefix: str | None = None,
    debug_out_dir: Path | None = None,
) -> np.ndarray:
    """
    Loads an image and returns (N,3) target points on z=0 plane in world coordinates.
    """
    set_seed(seed)
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # denoise a bit
    blur = cv2.GaussianBlur(img, (5, 5), 0)

    # Otsu threshold
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # automatically choose ink polarity
    ink = _choose_ink_mask_from_otsu(th)
    if invert:
        ink = 1 - ink

    # cleanup + (optionally) keep large components, then crop to content
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if min_component_area_px > 0:
        ink = _keep_large_components(ink, min_area=min_component_area_px)
    # For Task1 we still crop to content; Task2 can disable cropping by passing a
    # large pad via debug settings if desired. To keep behavior simple, we always
    # crop here as before.
    img, ink = _crop_to_mask(img, ink, pad=20)

    if method == "edges":
        binary = _outline(ink)
    elif method == "skeleton":
        binary = _skeletonize(ink)
    else:
        raise ValueError("method must be 'skeleton' or 'edges'")

    # Optional debug outputs (used by Task2)
    if debug_out_dir is not None and debug_prefix is not None:
        debug_out = Path(debug_out_dir)
        debug_out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_out / f"{debug_prefix}_mask.png"), (ink * 255).astype(np.uint8))
        cv2.imwrite(str(debug_out / f"{debug_prefix}_binary.png"), (binary * 255).astype(np.uint8))

    pts_px = points_from_binary(
        binary,
        N=N,
        seed=seed,
        ensure_component_coverage=ensure_component_coverage,
        min_points_per_component=min_points_per_component,
        min_component_area_px=min_component_area_px,
    )
    pts_xy = normalize_points_to_world(pts_px, world_width=world_width, world_height=world_height)
    pts_xyz = np.hstack([pts_xy, np.zeros((N, 1))])
    return pts_xyz


def _load_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # Try common fonts; fallback to default PIL font
    try:
        return ImageFont.truetype("DejaVuSans.ttf", font_size)
    except Exception:
        try:
            # Matplotlib usually ships DejaVuSans
            import matplotlib
            from pathlib import Path as P
            font_path = P(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
            return ImageFont.truetype(str(font_path), font_size)
        except Exception:
            return ImageFont.load_default()


def render_text_image(
    text: str,
    out_path: Path,
    image_size=(1600, 600),
    font_size: int = 180,
    margin: int = 40,
) -> None:
    """
    Render text into a clean image (black on white) for reproducible Task 2.
    """
    W, H = image_size
    img = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)

    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (W - tw) // 2
    y = (H - th) // 2

    draw.text((x, y), text, font=font, fill=0)
    img.save(str(out_path))

