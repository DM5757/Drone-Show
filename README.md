# Numerical Programming Drone Show (NP Final Project)

This repo solves 3 tasks:
1) Task 1: Initial swarm -> handwritten name formation
2) Task 2: Name -> "Happy New Year!" formation
3) Task 3: Greeting -> video object's silhouette, then tracks the silhouette motion

## Setup
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt

## Quick demo (generates demo image and synthetic video)
python -m dronesim.make_demo_assets --out_dir data

## Task 1 (handwritten name)
python -m dronesim.run_task1 --name_image data/demo_name.png --N 400 --out_dir outputs/task1

## Task 2 (transition to greeting)
python -m dronesim.run_task2 --prev_npz outputs/task1/trajectories.npz --N 400 --out_dir outputs/task2

## Task 3 (video silhouette tracking)
# Use synthetic demo:
python -m dronesim.run_task3 --video data/demo_video.mp4 --prev_npz outputs/task2/trajectories.npz --N 400 --out_dir outputs/task3

### Task 3 synthetic video generation (clean silhouette, preview-friendly)

- Generate a **clean filled-silhouette** video (recommended for clean edges):

```bash
python -m dronesim.make_task3_video --out data/task3_clean_circle.avi --shape circle --seconds 12 --fps 30 --width 960 --height 540
```

- Square variant:

```bash
python -m dronesim.make_task3_video --out data/task3_clean_square.avi --shape square --seconds 12 --fps 30 --width 960 --height 540
```

- Quick OpenCV sanity check (prints ok/frame shape/fps/frame-count):

```bash
python -c "import cv2; p='data/task3_clean_circle.avi'; v=cv2.VideoCapture(p); ok,fr=v.read(); print('ok=',ok,'shape=',None if fr is None else fr.shape,'fps=',v.get(cv2.CAP_PROP_FPS),'frames=',int(v.get(cv2.CAP_PROP_FRAME_COUNT))); v.release()"
```

Notes:
- VS Code / Cursor preview can be flaky for MP4; **AVI (XVID)** is the default output in `dronesim/make_task3_video.py`.
- If you need MP4 anyway, set `--out ...mp4`.

## Tests
pytest -q
