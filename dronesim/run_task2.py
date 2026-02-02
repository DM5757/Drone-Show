"""
Entry point for running task 2.

Task 2: Transition from the Task1 final configuration (name formation)
to a greeting text (e.g., "Happy New Year!") using a first-order model
with the same collision-avoidance field as Task1.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from .config import SimulationParams
from .utils import ensure_dir, save_npz_trajectories, load_npz_trajectories, clamp_norm, smoothstep
from .task1_simple import build_targets_from_image, hungarian_assign, _repulsion_field
from .dynamics import min_pairwise_distance
from .visualize import animate_3d, animate_topdown


def _render_text_image(
    text: str,
    out_path: Path,
    img_w: int,
    img_h: int,
    font_size: int,
    stroke_width: int,
) -> tuple[list[str], int, int]:
    """
    Deterministic text renderer: white background, black centered text,
    using DejaVu Sans found via matplotlib's font_manager.

    Supports explicit newlines in `text`. Returns (lines, final_font_size, margin_px).
    """
    font_path = font_manager.findfont("DejaVu Sans")
    # start from requested font size and scale down if needed to fit inside margins
    font_size_cur = int(font_size)
    min_font_size = 40
    img_min_dim = min(img_w, img_h)
    margin_px = max(int(0.08 * img_min_dim), 40)

    while True:
        font = ImageFont.truetype(font_path, font_size_cur)
        img = Image.new("L", (img_w, img_h), 255)
        draw = ImageDraw.Draw(img)

        lines = text.split("\n")
        if not lines:
            lines = [""]

        line_bboxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
        line_heights = [bbox[3] - bbox[1] for bbox in line_bboxes]
        line_widths = [bbox[2] - bbox[0] for bbox in line_bboxes]
        block_width = max(line_widths) if line_widths else 0

        # line spacing proportional to current font size
        line_spacing_px = int(0.25 * font_size_cur)
        total_height = sum(line_heights) + line_spacing_px * max(0, len(lines) - 1)

        if (
            block_width + 2 * margin_px <= img_w
            and total_height + 2 * margin_px <= img_h
        ) or font_size_cur <= min_font_size:
            break

        # scale font down and retry
        font_size_cur = max(min_font_size, int(font_size_cur * 0.95))

    # final render with chosen font size and spacing
    font = ImageFont.truetype(font_path, font_size_cur)
    img = Image.new("L", (img_w, img_h), 255)
    draw = ImageDraw.Draw(img)

    line_bboxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    line_heights = [bbox[3] - bbox[1] for bbox in line_bboxes]
    line_widths = [bbox[2] - bbox[0] for bbox in line_bboxes]
    block_width = max(line_widths) if line_widths else 0
    line_spacing_px = int(0.25 * font_size_cur)
    total_height = sum(line_heights) + line_spacing_px * max(0, len(lines) - 1)

    block_x = (img_w - block_width) // 2
    block_y = (img_h - total_height) // 2

    y = block_y
    for line, bbox, h in zip(lines, line_bboxes, line_heights):
        w = bbox[2] - bbox[0]
        x = block_x + (block_width - w) // 2
        draw.text((x, y), line, font=font, fill=0, stroke_width=stroke_width, stroke_fill=0)
        y += h + line_spacing_px

    img.save(str(out_path))
    return lines, font_size_cur, margin_px


def _simulate_task2_transition(
    x0_xy: np.ndarray,
    targets_xy: np.ndarray,
    T: float,
    dt: float,
    move_duration: float,
    k_att: float,
    v_max: float,
    k_rep: float,
    R_safe: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    First-order dynamics for Task2, starting from the Task1 final configuration.

    target_i(t) = (1 - s(t)) * x0_i + s(t) * assigned_targets_i,
    with s(t) = smoothstep(t / move_duration) in [0,1].

    Collision avoidance uses the same repulsion field as Task1.
    """
    x0 = np.asarray(x0_xy, dtype=float)
    targets = np.asarray(targets_xy, dtype=float)
    N = x0.shape[0]

    steps = int(np.round(T / dt)) + 1
    times = np.linspace(0.0, T, steps)
    traj = np.zeros((steps, N, 2), dtype=float)
    traj[0] = x0

    move_T = max(0.0, float(move_duration))

    for k in range(1, steps):
        t = times[k]
        x = traj[k - 1]
        if move_T > 0.0:
            u = max(0.0, min(1.0, t / move_T))
        else:
            u = 1.0
        s = smoothstep(np.array(u, dtype=float))
        s = float(s)
        target = (1.0 - s) * x0 + s * targets

        v_att = k_att * (target - x)
        v_rep = _repulsion_field(x, k_rep=k_rep, R_safe=R_safe)
        v = v_att + v_rep
        v = clamp_norm(v, v_max)

        traj[k] = x + dt * v

    return traj, times


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 2: transition from Task1 result to greeting text")
    ap.add_argument("--prev_npz", type=str, required=True, help="Path to Task1 trajectories.npz")
    ap.add_argument("--N", type=int, default=-1, help="Number of drones; if <0, inferred from prev_npz")
    ap.add_argument("--out_dir", type=str, default="outputs/task2")
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--T", type=float, default=9.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--text", type=str, default="Happy\nNew Year!")
    ap.add_argument("--font_size", type=int, default=180)
    ap.add_argument("--img_w", type=int, default=1600)
    ap.add_argument("--img_h", type=int, default=450)
    ap.add_argument("--stroke_width", type=int, default=2)
    ap.add_argument("--case_tag", type=str, default="task2")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    params = SimulationParams(dt=args.dt, T=args.T)
    params.seed = int(args.seed)

    # Normalize text to support explicit "\n" sequences
    text_raw = args.text
    text_normalized = text_raw.replace("\\r\\n", "\n").replace("\\n", "\n").strip()

    # Load previous Task1 result
    prev_traj, prev_meta = load_npz_trajectories(Path(args.prev_npz))
    N_prev = int(prev_traj.shape[1])
    if args.N is None or int(args.N) < 0:
        N = N_prev
    else:
        N = int(args.N)
        if N != N_prev:
            raise ValueError(f"prev_npz has N={N_prev} but you passed N={N}")

    # Initial condition from Task1 final frame
    x_start = prev_traj[-1, :N].copy()  # (N,3)
    x0_xy = x_start[:, :2]

    # Render greeting text deterministically
    text_img = out_dir / "task2_text.png"
    text_lines, final_font_size, margin_px = _render_text_image(
        text=text_normalized,
        out_path=text_img,
        img_w=int(args.img_w),
        img_h=int(args.img_h),
        font_size=int(args.font_size),
        stroke_width=int(args.stroke_width),
    )

    # Build 2D targets from rendered text image (same pipeline as Task1)
    targets_xy, chosen_r_min, chosen_scale, candidate_points_count, border_trim_frac = build_targets_from_image(
        text_img,
        N=N,
        seed=params.seed,
        border_trim_frac=0.0,
        candidate_mult=12.0,
    )

    # Task2 dynamics parameters (reuse Task1-like values)
    move_duration = min(float(args.T), 6.0)
    k_att = 2.5
    v_max = 1.5
    k_rep = 1.0
    R_safe = 0.9 * chosen_r_min

    # Debug preview of greeting targets
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.scatter(targets_xy[:, 0], targets_xy[:, 1], s=4)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    preview_title = "Task2 targets preview: " + " / ".join(text_lines)
    ax.set_title(preview_title)
    fig.tight_layout()
    (out_dir / "targets_preview.png").parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "targets_preview.png", dpi=200)
    plt.close(fig)

    # Fixed one-to-one assignment and stats
    perm = hungarian_assign(x0_xy, targets_xy)
    assigned_targets_xy = targets_xy[perm]
    assign_err = np.linalg.norm(x0_xy - assigned_targets_xy, axis=1)
    assign_mean = float(assign_err.mean())
    assign_max = float(assign_err.max())

    # Simulate Task2 transition
    traj_xy, times = _simulate_task2_transition(
        x0_xy=x0_xy,
        targets_xy=assigned_targets_xy,
        T=float(args.T),
        dt=float(args.dt),
        move_duration=move_duration,
        k_att=k_att,
        v_max=v_max,
        k_rep=k_rep,
        R_safe=R_safe,
    )

    steps = traj_xy.shape[0]
    # lift to 3D with z from previous final frame
    z = x_start[:, 2][None, :].repeat(steps, axis=0)
    z = z.reshape(steps, N, 1)
    traj = np.concatenate([traj_xy, z], axis=2)

    # Safety and convergence diagnostics
    Xf = traj[-1]
    dmin = min_pairwise_distance(Xf)
    print(f"[Task2] Final min pairwise distance: {dmin:.4f} (R_safe={R_safe:.4f})")

    # Distance to greeting targets (2D)
    Xf_xy = traj_xy[-1]
    err = np.linalg.norm(Xf_xy - assigned_targets_xy, axis=1)
    mean_err = float(err.mean())
    max_err = float(err.max())
    pct_within_010 = float((err < 0.10).mean() * 100.0)
    pct_within_005 = float((err < 0.05).mean() * 100.0)
    print(f"[Task2] Mean dist to greeting target: {mean_err:.4f}, max: {max_err:.4f}")
    print(f"[Task2] % drones within 0.10m of greeting: {pct_within_010:.2f}%")
    print(f"[Task2] % drones within 0.05m of greeting: {pct_within_005:.2f}%")

    # Motion diagnostics
    if steps >= 2:
        v_last = (traj_xy[-1] - traj_xy[-2]) / float(args.dt)
        speed_last = np.linalg.norm(v_last, axis=1)
        mean_speed_last = float(speed_last.mean())
    else:
        mean_speed_last = 0.0

    # Save trajectories + meta
    meta = {
        "task": 2,
        "N": N,
        "dt": float(args.dt),
        "T": float(args.T),
        "seed": int(params.seed),
        "text": args.text,
        "prev": str(args.prev_npz),
        "assignment_pi": perm.tolist(),
    }
    save_npz_trajectories(out_dir / "trajectories.npz", traj, meta=meta)

    # Aggregate params.json similar to Task1
    render_fps = 30
    try:
        import scipy as _scipy  # type: ignore
        scipy_version = _scipy.__version__
    except Exception:
        scipy_version = None
    try:
        import matplotlib as _mpl  # type: ignore
        matplotlib_version = _mpl.__version__
    except Exception:
        matplotlib_version = None
    try:
        import cv2 as _cv2  # type: ignore
        cv2_version = _cv2.__version__
    except Exception:
        cv2_version = None

    params_json = {
        "task": 2,
        "case_tag": args.case_tag,
        "prev_npz": str(args.prev_npz),
        "input_text": text_normalized,
        "text_image": str(text_img),
        "N": N,
        "dt": float(args.dt),
        "T": float(args.T),
        "render_fps": render_fps,
        "seed": int(params.seed),
        "font": {
            "font_name": "DejaVu Sans",
            "font_size": int(final_font_size),
            "image_width": int(args.img_w),
            "image_height": int(args.img_h),
            "text_raw": text_raw,
            "text_normalized": text_normalized,
            "text_lines": text_lines,
            "line_spacing_px": int(0.25 * final_font_size),
            "margin_px": int(margin_px),
        },
        "targets": {
            "candidate_points_count": candidate_points_count,
            "final_target_count": int(N),
            "chosen_scale": float(chosen_scale),
            "chosen_r_min": float(chosen_r_min),
            "border_trim_frac": float(border_trim_frac),
        },
        "safety": {
            "R_safe": float(R_safe),
            "R_safe_explanation": "R_safe = 0.9 * chosen_r_min",
            "final_min_pairwise_distance": float(dmin),
        },
        "dynamics": {
            "model": "first_order_overdamped",
            "move_duration": float(move_duration),
            "k_att": float(k_att),
            "k_rep": float(k_rep),
            "v_max": float(v_max),
            "initial_source": "Task1 final frame (prev_npz)",
        },
        "assignment": {
            "mean_initial_assignment_dist": float(assign_mean),
            "max_initial_assignment_dist": float(assign_max),
        },
        "metrics": {
            "mean_dist_to_greeting": float(mean_err),
            "max_dist_to_greeting": float(max_err),
            "pct_within_0.10": float(pct_within_010),
            "pct_within_0.05": float(pct_within_005),
            "mean_speed_last": float(mean_speed_last),
        },
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy_version,
            "matplotlib_version": matplotlib_version,
            "cv2_version": cv2_version,
        },
    }
    (out_dir / "params.json").write_text(json.dumps(params_json, indent=2), encoding="utf-8")

    # Visual overlay of final positions vs greeting targets
    fig_final, ax_final = plt.subplots(figsize=(6, 3))
    ax_final.scatter(assigned_targets_xy[:, 0], assigned_targets_xy[:, 1], s=6, c="C0", label="Greeting targets")
    ax_final.scatter(Xf_xy[:, 0], Xf_xy[:, 1], s=6, c="C3", alpha=0.7, label="Final drones")
    ax_final.set_aspect("equal", adjustable="box")
    ax_final.set_xlabel("x")
    ax_final.set_ylabel("y")
    ax_final.set_title("Task2: Final positions vs greeting targets")
    ax_final.legend(loc="best", fontsize=8)
    fig_final.tight_layout()
    fig_final.savefig(out_dir / "final_vs_targets.png", dpi=200)
    plt.close(fig_final)

    # Animations from trajectory (both 3D and top-down, mp4+gif)
    animate_3d(
        traj,
        out_path=out_dir / "animation",
        fps=render_fps,
        title="Task 2: Greeting Transition",
        dt=float(args.dt),
        gif_only=False,
    )
    animate_topdown(
        traj,
        out_path=out_dir / "animation_topdown",
        bounds_xy=None,
        fps=render_fps,
        title="Task 2: Greeting (Top-down)",
        dt=float(args.dt),
        gif_only=False,
    )
    print(f"[Task2] Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()

