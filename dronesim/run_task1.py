"""
Entry point for running task 1.
"""
from __future__ import annotations
import argparse
import json
import platform
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from .config import SimulationParams
from .utils import ensure_dir, set_seed, save_npz_trajectories
from .dynamics import min_pairwise_distance
from .visualize import animate_3d, animate_topdown
from .task1_simple import build_targets_from_image, hungarian_assign, simulate_task1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name_image", type=str, required=True)
    ap.add_argument("--N", type=int, default=400)
    ap.add_argument("--out_dir", type=str, default="outputs/task1")
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--T", type=float, default=30.0)
    ap.add_argument("--debug", type=int, default=1)
    ap.add_argument("--no_anim", action="store_true", help="Skip animation rendering for faster runs")
    ap.add_argument(
        "--init_mode",
        type=str,
        choices=["line", "square", "cube"],
        default="square",
        help="Initial configuration: line, square, or cube",
    )
    ap.add_argument(
        "--init_scale",
        type=float,
        default=1.0,
        help="Scale factor for initial configuration size",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed (used consistently for targets and initial positions)",
    )
    ap.add_argument(
        "--case_tag",
        type=str,
        default="real",
        help="Case tag for distinguishing different Task1 runs (e.g., real/fail/demo)",
    )
    ap.add_argument(
        "--fail_ok",
        action="store_true",
        help="If set, record failure-case diagnostics instead of raising on target extraction errors",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    params = SimulationParams(dt=args.dt, T=args.T)
    # use user-provided seed everywhere
    params.seed = int(args.seed)
    set_seed(params.seed)

    N = int(args.N)

    # Build 2D targets from image (world coordinates) with Poisson filtering and border trim
    image_path = Path(args.name_image)
    try:
        targets_xy, chosen_r_min, chosen_scale, candidate_points_count, border_trim_frac = build_targets_from_image(
            image_path,
            N=N,
            seed=params.seed,
        )
    except ValueError as e:
        if not args.fail_ok:
            raise

        # Failure-case recording mode: capture full context and exit gracefully
        ensure_dir(out_dir)

        # environment versions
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

        failure_report = {
            "task": 1,
            "case_tag": args.case_tag,
            "input_image": str(image_path),
            "N": N,
            "dt": float(params.dt),
            "T": float(params.T),
            "seed": int(params.seed),
            "init_mode": args.init_mode,
            "init_scale": float(args.init_scale),
            "error_message": str(e),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "environment": {
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "scipy_version": scipy_version,
                "matplotlib_version": matplotlib_version,
                "cv2_version": cv2_version,
            },
        }
        (out_dir / "failure_report.json").write_text(
            json.dumps(failure_report, indent=2),
            encoding="utf-8",
        )

        # Copy input image into out_dir for forensic inspection
        if image_path.exists():
            dst = out_dir / f"input_image_copy{image_path.suffix}"
            try:
                shutil.copy2(image_path, dst)
            except Exception:
                pass

        print(f"[Task1] FAILURE CASE RECORDED: {e}")
        return

    # Task 1 specific tuning parameters based on chosen minimum spacing
    move_duration = 6.0
    k_att = 2.5  # moderate attraction
    v_max = 1.5  # smaller max speed for settling
    k_rep = 1.0  # strong repulsion to prevent collisions
    R_safe = 0.9 * chosen_r_min  # safety radius slightly smaller than minimum spacing
    params.k_rep = k_rep
    params.R_safe = R_safe

    # debug outputs: save targets as CSV/NPY and 2D preview scatter
    if args.debug:
        csv_path = out_dir / "targets_xy.csv"
        np.savetxt(csv_path, targets_xy, delimiter=",", header="x,y", comments="")
        np.save(out_dir / "targets_xy.npy", targets_xy)

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.scatter(targets_xy[:, 0], targets_xy[:, 1], s=4)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Task1 targets preview")
        fig.tight_layout()
        preview_path = out_dir / "targets_preview.png"
        fig.savefig(preview_path, dpi=200)
        plt.close(fig)

    # bounds from targets (for readable text in animations)
    t_xmin = float(targets_xy[:, 0].min())
    t_xmax = float(targets_xy[:, 0].max())
    t_ymin = float(targets_xy[:, 1].min())
    t_ymax = float(targets_xy[:, 1].max())
    pad = 0.4
    bounds = (t_xmin - pad, t_xmax + pad, t_ymin - pad, t_ymax + pad)

    # initial positions sampled in a region derived from the target bbox
    init_bbox = (t_xmin - 0.5, t_xmax + 0.5, t_ymin - 0.5, t_ymax + 0.5)

    def make_initial_positions(
        N: int,
        mode: str,
        bbox: tuple[float, float, float, float],
        init_scale: float,
        seed: int,
        z0: float = 0.5,
    ) -> np.ndarray:
        xmin, xmax, ymin, ymax = bbox
        rng = np.random.default_rng(seed)
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        half_w = 0.5 * (xmax - xmin) * init_scale
        half_h = 0.5 * (ymax - ymin) * init_scale

        if mode == "line":
            x = rng.uniform(xmin, xmax, size=N)
            y = np.full(N, 0.5 * (ymin + ymax))
            z = np.zeros(N)
        elif mode == "square":
            x = rng.uniform(cx - half_w, cx + half_w, size=N)
            y = rng.uniform(cy - half_h, cy + half_h, size=N)
            z = np.zeros(N)
        elif mode == "cube":
            x = rng.uniform(cx - half_w, cx + half_w, size=N)
            y = rng.uniform(cy - half_h, cy + half_h, size=N)
            z = rng.uniform(-z0 * init_scale, z0 * init_scale, size=N)
        else:
            raise ValueError(f"Unknown init_mode: {mode}")

        return np.stack([x, y, z], axis=1)

    x0_3d = make_initial_positions(
        N=N,
        mode=args.init_mode,
        bbox=init_bbox,
        init_scale=float(args.init_scale),
        seed=params.seed,
        z0=0.0,  # keep z ~ 0 for current 2D-first-order model
    )
    x0_xy = x0_3d[:, :2]

    # fixed one-to-one assignment and simple first-order simulation
    perm = hungarian_assign(x0_xy, targets_xy)
    assigned_targets_xy = targets_xy[perm]
    np.save(out_dir / "assigned_targets.npy", assigned_targets_xy)

    traj_xy, times = simulate_task1(
        x0=x0_xy,
        assigned_targets=assigned_targets_xy,
        T=params.T,
        dt=params.dt,
        move_duration=move_duration,
        k_att=k_att,
        v_max=v_max,
        k_rep=k_rep,
        R_safe=R_safe,
    )

    steps = traj_xy.shape[0]
    # lift to 3D with z=0 for visualization
    z = np.zeros((steps, N, 1), dtype=float)
    traj = np.concatenate([traj_xy, z], axis=2)

    # basic checks and diagnostics (all in 2D for convergence metrics)
    Xf_xy = traj_xy[-1]               # (N,2) final positions
    Tf_xy = assigned_targets_xy       # (N,2) assigned final targets per drone
    X0_xy = x0_xy

    # safety: minimum pairwise distance at final frame (in 3D, but z=0)
    dmin = min_pairwise_distance(traj[-1])
    print(f"[Task1] Border trim fraction: {border_trim_frac:.4f}")
    print(f"[Task1] Chosen scale factor: {chosen_scale:.2f}x")
    print(f"[Task1] Chosen minimum spacing (r_min): {chosen_r_min:.4f}")
    print(f"[Task1] R_safe (0.9 * r_min): {params.R_safe:.4f}")
    print(f"[Task1] Init mode: {args.init_mode}, init_scale: {args.init_scale}")
    print(f"[Task1] Final min pairwise distance: {dmin:.4f} (R_safe={params.R_safe:.4f})")

    # convergence: distances to assigned targets (2D)
    err = np.linalg.norm(Xf_xy - Tf_xy, axis=1)
    mean_err = float(err.mean())
    max_err = float(err.max())
    pct_within_010 = float((err < 0.10).mean() * 100.0)
    pct_within_005 = float((err < 0.05).mean() * 100.0)
    print(f"[Task1] Mean dist to target: {mean_err:.4f}, max: {max_err:.4f}")
    print(f"[Task1] % drones within 0.10m of target: {pct_within_010:.2f}%")
    print(f"[Task1] % drones within 0.05m of target: {pct_within_005:.2f}%")

    # motion diagnostics
    if steps >= 2:
        v_last = (traj_xy[-1] - traj_xy[-2]) / params.dt
        speed_last = np.linalg.norm(v_last, axis=1)
        mean_speed_last = float(speed_last.mean())
    else:
        mean_speed_last = 0.0
    disp = np.linalg.norm(Xf_xy - X0_xy, axis=1)
    mean_disp = float(disp.mean())
    print(f"[Task1] Mean speed at last step: {mean_speed_last:.4f}")
    print(f"[Task1] Mean ||x_final - x0||: {mean_disp:.4f}")

    # persist metrics alongside trajectories for later inspection
    metrics_lines = [
        f"task = 1",
        f"N = {N}",
        f"dt = {params.dt}",
        f"T = {params.T}",
        f"seed = {params.seed}",
        f"chosen_scale = {chosen_scale:.6f}",
        f"chosen_r_min = {chosen_r_min:.6f}",
        f"R_safe = {params.R_safe:.6f}",
        f"final_min_pairwise_distance = {dmin:.6f}",
        f"mean_assigned_dist = {mean_err:.6f}",
        f"max_assigned_dist = {max_err:.6f}",
        f"pct_within_0.10 = {pct_within_010:.3f}",
        f"pct_within_0.05 = {pct_within_005:.3f}",
        f"mean_speed_last = {mean_speed_last:.6f}",
        f"mean_displacement = {mean_disp:.6f}",
    ]
    (out_dir / "metrics.txt").write_text("\n".join(metrics_lines) + "\n", encoding="utf-8")

    # aggregate parameters for full reproducibility
    render_fps = 30
    init_bbox_dict = {
        "xmin": init_bbox[0],
        "xmax": init_bbox[1],
        "ymin": init_bbox[2],
        "ymax": init_bbox[3],
    }

    # environment versions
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
        "task": 1,
        "input_image": str(args.name_image),
        "case_tag": args.case_tag,
        "N": N,
        "dt": float(params.dt),
        "T": float(params.T),
        "render_fps": render_fps,
        "seed": int(params.seed),
        "init_mode": args.init_mode,
        "init_scale": float(args.init_scale),
        "init_bbox": init_bbox_dict,
        "targets": {
            "candidate_points_count": candidate_points_count,
            "final_target_count": int(N),
            "chosen_scale": float(chosen_scale),
            "chosen_r_min": float(chosen_r_min),
            "border_trim_frac": float(border_trim_frac),
        },
        "safety": {
            "R_safe": float(params.R_safe),
            "R_safe_explanation": "R_safe = 0.9 * chosen_r_min",
            "final_min_pairwise_distance": float(dmin),
        },
        "dynamics": {
            "model": "first_order_overdamped",
            "move_duration": float(move_duration),
            "k_att": float(k_att),
            "k_rep": float(k_rep),
            "v_max": float(v_max),
            "initial_velocity": "zero (first-order model)",
        },
        "metrics": {
            "mean_assigned_dist": float(mean_err),
            "max_assigned_dist": float(max_err),
            "pct_within_0.10": float(pct_within_010),
            "pct_within_0.05": float(pct_within_005),
            "mean_speed_last": float(mean_speed_last),
            "mean_displacement": float(mean_disp),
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

    # debug overlay of final positions vs assigned targets in xy-plane
    fig_final, ax_final = plt.subplots(figsize=(6, 3))
    ax_final.scatter(Tf_xy[:, 0], Tf_xy[:, 1], s=6, c="C0", label="Assigned targets")
    ax_final.scatter(Xf_xy[:, 0], Xf_xy[:, 1], s=6, c="C3", alpha=0.7, label="Final drones")
    ax_final.set_aspect("equal", adjustable="box")
    ax_final.set_xlabel("x")
    ax_final.set_ylabel("y")
    ax_final.set_title("Task1: Final positions vs assigned targets")
    ax_final.legend(loc="best", fontsize=8)
    fig_final.tight_layout()
    (out_dir / "final_vs_targets.png").parent.mkdir(parents=True, exist_ok=True)
    fig_final.savefig(out_dir / "final_vs_targets.png", dpi=200)
    plt.close(fig_final)

    meta = {
        "task": 1,
        "N": N,
        "dt": params.dt,
        "T": params.T,
        "seed": params.seed,
        "name_image": str(args.name_image),
        "assignment_pi": perm.tolist(),
    }
    save_npz_trajectories(out_dir / "trajectories.npz", traj, meta=meta)

    # Save animations unless disabled
    if not args.no_anim:
        animate_3d(
            traj,
            out_path=out_dir / "animation.gif",
            fps=30,
            title="Task 1: Name Formation",
            dt=params.dt,
        )
        animate_topdown(
            traj,
            out_path=out_dir / "animation_topdown.gif",
            bounds_xy=bounds,
            fps=30,
            title="Task 1: Name (Top-down)",
            dt=params.dt,
        )
    print(f"[Task1] Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()


