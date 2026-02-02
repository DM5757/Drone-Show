"""
Entry point for running task 3.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import platform
import json
import matplotlib.pyplot as plt

from .config import SimulationParams
from .utils import ensure_dir, save_npz_trajectories, load_npz_trajectories
from .tasks import make_task3_targets_from_video, make_task3_target_fn_from_frames, make_transition_target_fn
from .dynamics import make_ivp_rhs, min_pairwise_distance
from .visualize import animate_3d, animate_topdown
from .assignment import hungarian_assignment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, required=True)
    ap.add_argument("--prev_npz", type=str, required=True)
    ap.add_argument("--N", type=int, default=None, help="If omitted, infer N from prev_npz")
    ap.add_argument("--out_dir", type=str, default="outputs/task3")
    ap.add_argument("--max_frames", type=int, default=-1, help="Max frames to extract (-1 means all)")
    ap.add_argument("--extract_stride", type=int, default=1, help="Frame stride for silhouette extraction")
    ap.add_argument("--dt", type=float, default=0.02, help="Integrator time step (default: 0.02)")
    ap.add_argument("--T", type=float, default=30.0, help="Total simulation duration including transition (default: 30.0)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--transition_T", type=float, default=8.0, help="Duration of transition from Task2 final to first silhouette (default: 8.0)")
    ap.add_argument("--kp", type=float, default=None, help="Attraction gain (default: 8.0 for filled_centroid, 6.0 otherwise)")
    ap.add_argument("--kd", type=float, default=None, help="Damping gain (default: 4.0 for filled_centroid, 3.0 otherwise)")
    ap.add_argument("--kv", type=float, default=None, help="Velocity tracking gain (default: 3.5 for filled_centroid, 2.5 otherwise)")
    ap.add_argument("--render_stride", type=int, default=5, help="Subsample frames for rendering (>=1)")
    ap.add_argument("--no_render", action="store_true")
    ap.add_argument("--render_fps", type=int, default=None, help="FPS for rendered MP4s (if None, auto-compute to match simulation duration)")
    ap.add_argument("--save_gif", action="store_true", help="Also save GIF files (animation.gif, animation_topdown.gif)")
    ap.add_argument("--loop_video", action="store_true", default=True, help="Loop video motion if tracking T exceeds video duration (default: True)")
    ap.add_argument("--no_loop_video", dest="loop_video", action="store_false", help="Disable video looping")
    ap.add_argument("--target_mode", choices=["contour", "filled", "filled_centroid"], default="filled_centroid", help="Target extraction mode: contour=boundary only, filled=interior points, filled_centroid=coherent tracking via centroid")
    ap.add_argument("--k_rep", type=float, default=None, help="Repulsion gain (if None, use default from SimulationParams)")
    ap.add_argument("--R_safe", type=float, default=None, help="Override safety distance (if None, computed from silhouette density)")
    ap.add_argument("--v_max", type=float, default=None, help="Override max velocity (if None, use default from SimulationParams)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    print("[Task3] Loading prev_npz")
    prev_traj, prev_meta = load_npz_trajectories(Path(args.prev_npz))
    N = int(args.N) if args.N is not None else int(prev_traj.shape[1])
    if prev_traj.shape[1] != N:
        raise ValueError(f"prev_npz has N={prev_traj.shape[1]} but you passed N={N}")

    print("[Task3] Extracting silhouette targets from video")
    max_frames = None if args.max_frames is None or int(args.max_frames) < 0 else int(args.max_frames)
    frames_xyz, frames_vxyz, fps, mapping_scale, derived_world_height, chosen_r_min = make_task3_targets_from_video(
        params=SimulationParams(seed=int(args.seed)),
        video_path=Path(args.video),
        N=N,
        max_frames=max_frames,
        progress_every=10,
        extract_stride=int(args.extract_stride),
        mode=str(args.target_mode),
    )
    
    # Compute safety distance from silhouette density
    R_safe_computed = 0.9 * chosen_r_min
    R_safe = float(args.R_safe) if args.R_safe is not None else R_safe_computed

    dt_video = 1.0 / fps
    dt = float(args.dt) if (args.dt is not None and args.dt > 0.0) else 0.02

    # T_total is the total desired duration (including transition)
    T_total = float(args.T) if (args.T is not None and args.T > 0.0) else 30.0
    transition_T = float(args.transition_T) if (args.transition_T is not None and args.transition_T > 0.0) else 8.0
    T_track = max(0.0, T_total - transition_T)  # Tracking phase duration
    
    # For transition phase params
    trans_params = SimulationParams(dt=dt, T=transition_T, seed=int(args.seed))
    
    # For tracking phase params (use T_track, not T_total)
    params = SimulationParams(dt=dt, T=T_track, seed=int(args.seed))
    
    # Set controller gains with defaults optimized for filled_centroid mode
    if args.target_mode == "filled_centroid":
        params.kp = float(args.kp) if args.kp is not None else 40.0
        params.kd = float(args.kd) if args.kd is not None else 16.0
        params.kv = float(args.kv) if args.kv is not None else 8.0
        params.v_max = float(args.v_max) if args.v_max is not None else 8.0
        params.k_rep = float(args.k_rep) if args.k_rep is not None else 0.03
    else:
        params.kp = float(args.kp) if args.kp is not None else 6.0
        params.kd = float(args.kd) if args.kd is not None else 3.0
        params.kv = float(args.kv) if args.kv is not None else 2.5
        params.v_max = float(args.v_max) if args.v_max is not None else 2.5
        params.k_rep = float(args.k_rep) if args.k_rep is not None else 0.12
    
    params.R_safe = R_safe
    # Set world dimensions to match video extraction (critical for correct scaling)
    params.world_width = 8.0  # Keep standard width
    params.world_height = float(derived_world_height)  # Match video aspect ratio
    # Also set for transition params
    trans_params.kp = params.kp
    trans_params.kd = params.kd
    trans_params.kv = 0.0  # No velocity tracking during transition
    trans_params.R_safe = params.R_safe
    trans_params.k_rep = params.k_rep
    trans_params.v_max = params.v_max
    trans_params.world_width = params.world_width
    trans_params.world_height = params.world_height
    # Save Task3 params with environment versions for reproducibility
    env = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    }
    try:
        import scipy
        env["scipy_version"] = scipy.__version__
    except Exception:
        pass
    try:
        import matplotlib
        env["matplotlib_version"] = matplotlib.__version__
    except Exception:
        pass
    try:
        import cv2
        env["cv2_version"] = cv2.__version__
    except Exception:
        pass
    params_json: dict[str, object] = {
        "task": 3,
        "video": str(args.video),
        "prev_npz": str(args.prev_npz),
        "N": N,
        "dt": float(params.dt),
        "T_total": float(T_total),
        "T_transition": float(transition_T),
        "T_tracking": float(T_track),
        "seed": int(args.seed),
        "fps_video": float(fps),
        "dt_video": float(dt_video),
        "max_frames": -1 if max_frames is None else int(max_frames),
        "extract_stride": int(args.extract_stride),
        "loop_video": bool(args.loop_video),
        "transition_T": float(transition_T),
        "gains": {"kp": params.kp, "kd": params.kd, "kv": params.kv},
        "render": {
            "no_render": bool(args.no_render),
            "render_stride": int(args.render_stride),
            "render_fps": int(args.render_fps) if args.render_fps is not None else None,
            "save_gif": bool(args.save_gif),
        },
        "mapping": {
            "mapping_scale": float(mapping_scale),
            "derived_world_height": float(derived_world_height),
            "world_width": float(params.world_width),
            "world_height": float(params.world_height),
        },
        "targets": {
            "mode": str(args.target_mode),
            "chosen_r_min": float(chosen_r_min),
        },
        "safety": {
            "R_safe": float(R_safe),
            "R_safe_computed": float(R_safe_computed),
            "R_safe_override": args.R_safe is not None,
        },
        "dynamics": {
            "k_rep": float(params.k_rep),
            "v_max": float(params.v_max),
            "k_rep_override": args.k_rep is not None,
            "v_max_override": args.v_max is not None,
        },
        "environment": env,
    }
    # Save initial params.json (will be updated with metrics at end)
    (out_dir / "params.json").write_text(json.dumps(params_json, indent=2), encoding="utf-8")

    x_start = prev_traj[-1].copy()
    v0 = np.zeros_like(x_start)

    # Phase A: transition from greeting to first silhouette frame
    # trans_params already set above with correct T=transition_T
    trans_params.save(out_dir / "transition_params.json")

    first_sil = frames_xyz[0]
    print("[Task3] Assigning drones to first silhouette frame (Hungarian, once)")
    pi0 = hungarian_assignment(x_start, first_sil)
    
    # Check both assignment directions to pick the best one
    # pi0 maps: drone i -> target pi0[i]
    # Option A: direct assignment
    assigned_A = first_sil[pi0]
    dist_A = np.mean(np.linalg.norm(x_start - assigned_A, axis=1))
    # Option B: inverse assignment (if Hungarian returned wrong direction)
    pi0_inv = np.argsort(pi0)
    assigned_B = first_sil[pi0_inv]
    dist_B = np.mean(np.linalg.norm(x_start - assigned_B, axis=1))
    
    if dist_A <= dist_B:
        perm = pi0
        assignment_mode = "direct"
        print(f"[Task3] Using direct assignment (mean_dist={dist_A:.4f} vs {dist_B:.4f})")
    else:
        perm = pi0_inv
        assignment_mode = "inverse"
        print(f"[Task3] Using inverse assignment (mean_dist={dist_B:.4f} vs {dist_A:.4f})")
    
    first_sil_assigned = first_sil[perm]

    trans_target_fn, _ = make_transition_target_fn(
        params=trans_params,
        start_pos=x_start,
        end_points=first_sil_assigned,
        use_altitude_layers=True,
    )
    trans_rhs = make_ivp_rhs(trans_params, trans_target_fn)
    y0_trans = np.concatenate([x_start.reshape(-1), v0.reshape(-1)])
    print("[Task3] Integrating transition phase")
    steps_trans = int(np.ceil(trans_params.T / trans_params.dt)) + 1
    t_trans = np.linspace(0.0, trans_params.T, steps_trans)
    st_trans = np.zeros((steps_trans, y0_trans.shape[0]), dtype=np.float64)
    st_trans[0] = y0_trans
    y = y0_trans.copy()
    for k in range(1, steps_trans):
        t = t_trans[k - 1]
        # RK4 step inline (avoid modifying integrators.py)
        k1 = trans_rhs(t, y)
        k2 = trans_rhs(t + trans_params.dt / 2, y + trans_params.dt * k1 / 2)
        k3 = trans_rhs(t + trans_params.dt / 2, y + trans_params.dt * k2 / 2)
        k4 = trans_rhs(t + trans_params.dt, y + trans_params.dt * k3)
        y = y + (trans_params.dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        st_trans[k] = y
        if k % 50 == 0 or k == steps_trans - 1:
            xk = y[: 3 * N].reshape(N, 3)
            Tk, _ = trans_target_fn(float(t_trans[k]))
            dmin_k = min_pairwise_distance(xk)
            md_k = float(np.mean(np.linalg.norm(xk - Tk, axis=1)))
            print(f"[Task3] transition step {k}/{steps_trans-1} t={t_trans[k]:.2f} dmin={dmin_k:.3f} mean_d={md_k:.3f}")
    traj_trans = st_trans[:, : 3 * N].reshape(st_trans.shape[0], N, 3)

    # Phase B: dynamic tracking of silhouette motion (shape preservation)
    # Keep the assigned target order consistent through time via the chosen perm.
    frames_xyz_assigned = frames_xyz[:, perm, :]
    frames_vxyz_assigned = frames_vxyz[:, perm, :]
    
    # Sanity check: for filled_centroid mode, verify temporal coherence
    if args.target_mode == "filled_centroid" and frames_xyz_assigned.shape[0] > 1:
        # Check that frame differences match centroid differences (within numerical noise)
        centroids_xyz = np.array([np.mean(frames_xyz_assigned[k], axis=0) for k in range(frames_xyz_assigned.shape[0])])
        centroid_diffs = centroids_xyz[1:] - centroids_xyz[:-1]
        frame_diffs = frames_xyz_assigned[1:] - frames_xyz_assigned[:-1]
        # For each frame, all points should move by the same amount (centroid motion)
        max_deviation = np.max([np.max(np.abs(frame_diffs[k] - centroid_diffs[k])) for k in range(len(centroid_diffs))])
        print(f"[Task3] Temporal coherence check: max deviation from centroid motion = {max_deviation:.6f}")
        if max_deviation > 0.01:
            print(f"[Task3] WARNING: Temporal coherence may be compromised (deviation > 0.01)")

    target_fn = make_task3_target_fn_from_frames(
        params,
        frames_xyz_assigned,
        frames_vxyz_assigned,
        fps=fps,
        loop_video=bool(args.loop_video),
    )
    rhs = make_ivp_rhs(params, target_fn)

    x_track0 = traj_trans[-1].copy()
    v_track0 = np.zeros_like(x_track0)
    y0 = np.concatenate([x_track0.reshape(-1), v_track0.reshape(-1)])

    print("[Task3] Integrating tracking phase")
    # Integrate tracking dynamics
    steps = int(np.ceil(params.T / params.dt)) + 1  # tracking steps only
    times = np.linspace(0.0, params.T, steps)
    states = np.zeros((steps, y0.shape[0]), dtype=np.float64)
    states[0] = y0
    y = y0.copy()
    for k in range(1, steps):
        t = times[k - 1]
        k1 = rhs(t, y)
        k2 = rhs(t + params.dt / 2, y + params.dt * k1 / 2)
        k3 = rhs(t + params.dt / 2, y + params.dt * k2 / 2)
        k4 = rhs(t + params.dt, y + params.dt * k3)
        y = y + (params.dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        states[k] = y
        
        if k % 50 == 0 or k == steps - 1:
            xk = y[: 3 * N].reshape(N, 3)
            Tk, _ = target_fn(float(times[k]))
            dmin_k = min_pairwise_distance(xk)
            md_k = float(np.mean(np.linalg.norm(xk - Tk, axis=1)))
            print(f"[Task3] track step {k}/{steps-1} t={times[k]:.2f} dmin={dmin_k:.3f} mean_d={md_k:.3f}")
    
    # Extract tracking trajectory (tracking phase only)
    traj_track = states[:, : 3 * N].reshape(states.shape[0], N, 3)
    
    # Compute time-averaged tracking metrics over the tracking phase ONLY
    tracking_errors: list[float] = []
    tracking_pct_010: list[float] = []
    tracking_pct_005: list[float] = []
    for k in range(steps):
        xk = traj_track[k]
        Tk, _ = target_fn(float(times[k]))
        dk = np.linalg.norm(xk - Tk, axis=1)
        tracking_errors.append(float(np.mean(dk)))
        tracking_pct_010.append(float(np.mean(dk < 0.10) * 100.0))
        tracking_pct_005.append(float(np.mean(dk < 0.05) * 100.0))
    
    mean_dist_over_time = float(np.mean(tracking_errors)) if tracking_errors else 0.0
    pct_within_010_over_time = float(np.mean(tracking_pct_010)) if tracking_pct_010 else 0.0
    pct_within_005_over_time = float(np.mean(tracking_pct_005)) if tracking_pct_005 else 0.0

    # concat
    traj = np.concatenate([traj_trans, traj_track], axis=0)

    dmin = min_pairwise_distance(traj[-1])
    print(f"[Task3] Final min pairwise distance: {dmin:.4f} (R_safe={params.R_safe})")
    print(f"[Task3] Video FPS={fps:.2f}, frames={frames_xyz.shape[0]}, total sim steps={traj.shape[0]}")
    # distance-to-target diagnostics at end of sim (use actual target frame at final sim time)
    final_t = float(T_track)  # Use tracking phase duration, not T_total
    Tf, _ = target_fn(final_t)
    Xf = traj[-1]
    d = np.linalg.norm(Xf - Tf, axis=1)
    mean_d = float(np.mean(d))
    max_d = float(np.max(d))
    pct_010 = float(np.mean(d < 0.10) * 100.0)
    pct_005 = float(np.mean(d < 0.05) * 100.0)
    print(f"[Task3] mean_dist_to_target={mean_d:.4f} max_dist_to_target={max_d:.4f}")
    print(f"[Task3] pct_within_0.10={pct_010:.2f} pct_within_0.05={pct_005:.2f}")

    meta = {
        "task": 3,
        "N": N,
        "dt": float(params.dt),
        "T_total": float(T_total),
        "T_transition": float(transition_T),
        "T_tracking": float(T_track),
        "fps": float(fps),
        "video": str(args.video),
        "prev": str(args.prev_npz),
        "pi0": pi0.tolist(),
        "perm": perm.tolist(),
        "assignment_mode": assignment_mode,
        "max_frames": int(args.max_frames),
        "gains": {"kp": params.kp, "kd": params.kd, "kv": params.kv},
        "metrics": {
            "final_min_pairwise_distance": float(dmin),
            "mean_dist_to_target": mean_d,
            "max_dist_to_target": max_d,
            "pct_within_0.10": pct_010,
            "pct_within_0.05": pct_005,
            "mean_dist_over_time": mean_dist_over_time,
            "pct_within_0.10_over_time": pct_within_010_over_time,
        },
    }
    save_npz_trajectories(out_dir / "trajectories.npz", traj, meta=meta)

    # Update params.json with final metrics and safety stats
    params_json["safety"].update({
        "final_min_pairwise_distance": float(dmin),
    })
    params_json["metrics"] = {
        "mean_dist_to_target": mean_d,
        "max_dist_to_target": max_d,
        "pct_within_0.10": pct_010,
        "pct_within_0.05": pct_005,
        "mean_dist_over_time": mean_dist_over_time,
        "pct_within_0.10_over_time": pct_within_010_over_time,
        "pct_within_0.05_over_time": pct_within_005_over_time,
    }
    params_json["assignment"] = {
        "mode": assignment_mode,
        "mean_initial_distance": float(min(dist_A, dist_B)),
    }
    params_json["video_stats"] = {
        "frames_extracted": int(frames_xyz.shape[0]),
        "total_sim_steps": int(traj.shape[0]),
    }
    params_path = out_dir / "params.json"
    params_path.write_text(json.dumps(params_json, indent=2), encoding="utf-8")
    print(f"[Task3] Saved params to: {params_path}")

    # If this is the designated failure-case folder (undersampled N),
    # write a short README explaining the failure mode.
    if out_dir.name == "task3_fail":
        readme_path = out_dir / "README_FAIL_TASK3.md"
        readme_lines = [
            "# Task 3 Failure Case: Undersampled Silhouette",
            "",
            f"- out_dir: {out_dir}",
            f"- video: {args.video}",
            f"- prev_npz (initial state): {args.prev_npz}",
            f"- N (number of drones): {N}",
            "",
            "## Failure reason",
            "This run deliberately uses too few drones to represent the video silhouette.",
            "With a small N, the swarm cannot approximate the continuous circle shape,",
            "so many drones remain far from their ideal target locations for most of the tracking phase.",
            "",
            "Key tracking metrics (tracking phase only):",
            f"- mean_dist_over_time = {mean_dist_over_time:.4f} m",
            f"- pct_within_0.10_over_time = {pct_within_010_over_time:.2f} %",
            f"- pct_within_0.05_over_time = {pct_within_005_over_time:.2f} %",
            "",
            "Final-frame shape quality indicators:",
            f"- mean_dist_to_target (final) = {mean_d:.4f} m",
            f"- max_dist_to_target (final) = {max_d:.4f} m",
            "",
            "Because N is intentionally small, these metrics stay poor even though the controller",
            "and video target extraction are functioning correctly. To fix the failure,",
            "increase N (e.g., to N=900) while keeping the same video and controller parameters.",
        ]
        readme_path.write_text("\n".join(readme_lines), encoding="utf-8")
        print(f"[Task3] Wrote failure-case README to: {readme_path}")

    # Debug previews of silhouette tracking targets
    try:
        print("[Task3] Saving target preview images")
        f0 = frames_xyz_assigned[0]
        fl = frames_xyz_assigned[-1]
        fig, ax = plt.subplots()
        ax.scatter(f0[:, 0], f0[:, 1], s=4)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("Task3 targets frame 0")
        (out_dir / "targets_preview_frame0.png").parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "targets_preview_frame0.png", dpi=140)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.scatter(fl[:, 0], fl[:, 1], s=4)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("Task3 targets last frame")
        fig.savefig(out_dir / "targets_preview_last.png", dpi=140)
        plt.close(fig)

        # Strip: few frames across the sequence
        F = frames_xyz_assigned.shape[0]
        idxs = np.linspace(0, F - 1, num=min(5, F), dtype=int)
        fig, axes = plt.subplots(1, len(idxs), figsize=(3 * len(idxs), 3))
        if len(idxs) == 1:
            axes = [axes]
        for ax, k in zip(axes, idxs):
            pts = frames_xyz_assigned[k]
            ax.scatter(pts[:, 0], pts[:, 1], s=2)
            ax.set_title(f"k={k}")
            ax.set_aspect("equal", adjustable="box")
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / "targets_preview_strip.png", dpi=140)
        plt.close(fig)
    except Exception as e:
        print(f"[Task3] Warning: failed to save target previews ({e})")

    if args.no_render:
        print("[Task3] Rendering disabled (--no_render)")
        print(f"[Task3] Saved outputs to: {out_dir}")
        return

    print("[Task3] Rendering")
    
    # Guardrail: Reload trajectory from NPZ to ensure we're rendering the correct data
    # This prevents any potential variable shadowing or accidental use of prev_traj
    npz_path = out_dir / "trajectories.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"[Task3] ERROR: trajectories.npz not found at {npz_path}. Cannot render.")
    
    traj_loaded, meta_loaded = load_npz_trajectories(npz_path)
    
    # Verify this is Task3 trajectory
    if meta_loaded.get("task") != 3:
        print(f"[Task3] WARNING: NPZ metadata shows task={meta_loaded.get('task')}, expected 3. Proceeding anyway.")
    
    # Verify shape matches expectations
    expected_steps = traj.shape[0]
    if traj_loaded.shape[0] != expected_steps:
        print(f"[Task3] WARNING: Trajectory shape mismatch. Expected {expected_steps} steps, got {traj_loaded.shape[0]}. Using loaded trajectory.")
    
    if traj_loaded.shape[1] != N:
        raise ValueError(f"[Task3] ERROR: Trajectory has N={traj_loaded.shape[1]}, expected {N}")
    
    # Use the reloaded trajectory for rendering (ensures correctness)
    traj_for_render = traj_loaded
    print(f"[Task3] Verified trajectory: {traj_for_render.shape[0]} steps, {traj_for_render.shape[1]} drones, task={meta_loaded.get('task', 'unknown')}")
    
    rs = max(1, int(args.render_stride))
    traj_r = traj_for_render[::rs]
    
    # Auto-compute render_fps to match simulation duration if not explicitly set
    if args.render_fps is None:
        render_fps = max(1, int(round(traj_r.shape[0] / T_total)))
        print(f"[Task3] Auto-computed render_fps={render_fps} to match T_total={T_total}s")
    else:
        render_fps = int(args.render_fps)
    
    print(f"[Task3] Render settings: steps={traj_for_render.shape[0]}, render_stride={rs}, render_fps={render_fps}, "
          f"approx_duration={traj_r.shape[0] / max(1, render_fps):.2f}s (target: {T_total:.2f}s)")
    
    # Determine title suffix for failure case
    title_suffix = " (FAIL)" if out_dir.name == "task3_fail" else ""
    
    animate_3d(
        traj_r,
        out_path=out_dir / "animation.mp4",
        fps=render_fps,
        dt=None,  # use pre-subsampled traj_r so duration ~ len(traj_r)/fps
        title=f"Task 3: Video Silhouette Tracking{title_suffix}",
        save_gif=bool(args.save_gif),
    )
    animate_topdown(
        traj_r,
        out_path=out_dir / "animation_topdown.mp4",
        fps=render_fps,
        dt=None,
        title=f"Task 3: Video Silhouette Tracking (Top-down){title_suffix}",
        save_gif=bool(args.save_gif),
    )
    print(f"[Task3] Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()


