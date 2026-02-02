# Task 3 Failure Case: Undersampled Silhouette

- out_dir: outputs\task3_fail
- video: data/task3_fail_noisy.avi
- prev_npz (initial state): outputs/task2/trajectories.npz
- N (number of drones): 900

## Failure reason
This run deliberately uses too few drones to represent the video silhouette.
With a small N, the swarm cannot approximate the continuous circle shape,
so many drones remain far from their ideal target locations for most of the tracking phase.

Key tracking metrics (tracking phase only):
- mean_dist_over_time = 0.4286 m
- pct_within_0.10_over_time = 0.57 %
- pct_within_0.05_over_time = 0.19 %

Final-frame shape quality indicators:
- mean_dist_to_target (final) = 0.5441 m
- max_dist_to_target (final) = 0.5483 m

Because N is intentionally small, these metrics stay poor even though the controller
and video target extraction are functioning correctly. To fix the failure,
increase N (e.g., to N=900) while keeping the same video and controller parameters.