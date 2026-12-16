"""Extract hand landmarks for every clip in notebook/clips.txt.

One .npz per clip holding `feats` (frames x 128) and `times` (seconds). Frames are
resized to 480x270, which is the geometry the browser feeds the model, and every
second frame is kept, which is plenty for a sequence the model samples 18 points
from. Already-extracted clips are skipped, so this can be re-run after an
interruption.

    python3 tools/extract_clips.py --clips ~/clips --out ~/feat_all

Needs mediapipe and opencv-python-headless, and models/hand_landmarker.task.
"""

import argparse
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "notebook", "clips.txt")
HF = "https://huggingface.co/datasets/GiaKietCP/Indian-Sign-Language/resolve/main"
FOLDER = {"Good_morning": "Good_Morning", "Happy": "happy"}
DIM = 128
TASK = os.path.join(os.path.dirname(__file__), "..", "models", "hand_landmarker.task")


def manifest():
    with open(MANIFEST) as f:
        return [line.strip() for line in f if line.strip()]


def download(root, rel):
    """Fetch one clip from the Hugging Face mirror if it is not on disk."""
    cls, name = rel.split("/")
    out = os.path.join(root, rel)
    if os.path.exists(out) and os.path.getsize(out) > 10000:
        return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    url = f"{HF}/{urllib.parse.quote(FOLDER.get(cls, cls))}/{urllib.parse.quote(name)}"
    for _ in range(3):
        try:
            urllib.request.urlretrieve(url, out)
            return out
        except Exception:
            pass
    return None


def frame_features(result):
    """21 landmarks per hand, wrist at the origin, scaled by the largest coordinate,
    hands ordered left to right, two hands plus two presence flags: 128 numbers."""
    hands = []
    for lm in result.hand_landmarks:
        pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
        pts = pts - pts[0].copy()
        scale = np.abs(pts).max()
        if scale > 1e-6:
            pts = pts / scale
        hands.append((float(pts.mean(axis=0)[0]), pts.reshape(-1)))
    hands.sort(key=lambda h: h[0])
    out = np.zeros(DIM, dtype=np.float32)
    for i, (_, vec) in enumerate(hands[:2]):
        out[i * 63:(i + 1) * 63] = vec
        out[126 + i] = 1.0
    return out


def extract(path, detector, stride=2, max_frames=180):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    feats, times, i = [], [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % stride == 0 and i < max_frames:
            small = cv2.cvtColor(cv2.resize(img, (480, 270)), cv2.COLOR_BGR2RGB)
            result = detector.detect(np.ascontiguousarray(small))
            feats.append(frame_features(result))
            times.append(i / fps)
        i += 1

One .npz per clip holding `feats` (frames x 128) and `times` (seconds). Frames are
resized to 480x270, which is the geometry the browser feeds the model, and every
second frame is kept, which is plenty for a sequence the model samples 18 points
from. Already-extracted clips are skipped, so this can be re-run after an
interruption.

    python3 tools/extract_clips.py --clips ~/clips --out ~/feat_all

Needs mediapipe and opencv-python-headless, and models/hand_landmarker.task.
"""

import argparse
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "notebook", "clips.txt")
HF = "https://huggingface.co/datasets/GiaKietCP/Indian-Sign-Language/resolve/main"
FOLDER = {"Good_morning": "Good_Morning", "Happy": "happy"}
DIM = 128
TASK = os.path.join(os.path.dirname(__file__), "..", "models", "hand_landmarker.task")


def manifest():
    with open(MANIFEST) as f:
        return [line.strip() for line in f if line.strip()]


def download(root, rel):
    """Fetch one clip from the Hugging Face mirror if it is not on disk."""
    cls, name = rel.split("/")
    out = os.path.join(root, rel)
    if os.path.exists(out) and os.path.getsize(out) > 10000:
        return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    url = f"{HF}/{urllib.parse.quote(FOLDER.get(cls, cls))}/{urllib.parse.quote(name)}"
    for _ in range(3):
        try:
            urllib.request.urlretrieve(url, out)
            return out
        except Exception:
            pass
    return None


def frame_features(result):
    """21 landmarks per hand, wrist at the origin, scaled by the largest coordinate,
    hands ordered left to right, two hands plus two presence flags: 128 numbers."""
    hands = []
    for lm in result.hand_landmarks:
        pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
        pts = pts - pts[0].copy()
        scale = np.abs(pts).max()
        if scale > 1e-6:
            pts = pts / scale
        hands.append((float(pts.mean(axis=0)[0]), pts.reshape(-1)))
    hands.sort(key=lambda h: h[0])
    out = np.zeros(DIM, dtype=np.float32)
    for i, (_, vec) in enumerate(hands[:2]):
        out[i * 63:(i + 1) * 63] = vec
        out[126 + i] = 1.0
    return out


def extract(path, detector, stride=2, max_frames=180):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    feats, times, i = [], [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % stride == 0 and i < max_frames:
            small = cv2.cvtColor(cv2.resize(img, (480, 270)), cv2.COLOR_BGR2RGB)
            result = detector.detect(np.ascontiguousarray(small))
            feats.append(frame_features(result))
            times.append(i / fps)
        i += 1
    cap.release()
    if not feats:
        return None
    return np.stack(feats).astype(np.float32), np.array(times, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=os.path.expanduser("~/clips"))
    ap.add_argument("--out", default=os.path.expanduser("~/feat_all"))
    ap.add_argument("--per-sign", type=int, default=0, help="only the first N clips of each sign")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rels = manifest()
    if args.per_sign:
        seen, keep = {}, []
        for rel in rels:
            cls = rel.split("/")[0]
            if seen.get(cls, 0) < args.per_sign:
                keep.append(rel)
                seen[cls] = seen.get(cls, 0) + 1
        rels = keep

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda r: download(args.clips, r), rels))

    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=TASK),
        num_hands=2, running_mode=vision.RunningMode.IMAGE,
        min_hand_detection_confidence=0.3))

    done = 0
    for rel in rels:
        dst = os.path.join(args.out, rel.replace("/", "__") + ".npz")
        if os.path.exists(dst):
            continue
        got = extract(os.path.join(args.clips, rel), detector)
        if got is None:
            continue
        np.savez_compressed(dst, feats=got[0], times=got[1])
        done += 1
    print(f"extracted {done}, cached {len(os.listdir(args.out))} of {len(rels)}")


if __name__ == "__main__":
    main()
