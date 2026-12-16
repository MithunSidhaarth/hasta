"""Score a model on clips degraded to look like a laptop camera rather than a studio.

Held-out dictionary clips are centre-cropped to 4:3 (a 640x480 webcam sees less of the
width), downscaled to 640x480, pushed through a random gamma and gain, and recompressed
at JPEG quality 35. The landmark extractor then runs on that degraded video, so a model
is judged on the same landmarks a webcam would hand it.

    python3 tools/evaluate_webcam.py --clips ~/clips --cache ~/webcam_feat \
        --models models/model.json ~/other_model.json

The first model listed is the reference. This is the number that predicts what a person
in front of a laptop sees; the clean held-out number from train_cnn.py does not.
"""

import argparse
import base64
import glob
import json
import os

import cv2
import numpy as np

from extract_clips import frame_features, manifest

CLASSES = ["Hello", "Thank_you", "Good_morning", "Mother", "Father", "Brother", "Sister",
           "Friend", "Teacher", "Doctor", "Police", "Book", "Pen", "Car", "Bus", "Train",
           "Cat", "Dog", "Bird", "Fish", "Tea", "Money", "Happy", "Red"]
T, DIM = 18, 128


def degrade(img, rng):
    h, w = img.shape[:2]
    width = int(h * 4 / 3)
    if width < w:
        x0 = (w - width) // 2
        img = img[:, x0:x0 + width]
    img = cv2.resize(img, (640, 480))
    gamma, gain = float(rng.uniform(0.75, 1.3)), float(rng.uniform(0.8, 1.2))
    img = np.clip(((img / 255.0) ** gamma) * 255.0 * gain, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 35])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def build_cache(clips_root, cache, per_sign=5, seed=7):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    task = os.path.join(os.path.dirname(__file__), "..", "models", "hand_landmarker.task")
    detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=task), num_hands=2,
        running_mode=vision.RunningMode.IMAGE, min_hand_detection_confidence=0.3))
    by_sign = {}
    for rel in manifest():
        by_sign.setdefault(rel.split("/")[0], []).append(rel)
    probe = [rel for sign in by_sign for rel in by_sign[sign][-per_sign:]]
    os.makedirs(cache, exist_ok=True)
    for rel in probe:
        dst = os.path.join(cache, rel.replace("/", "__") + ".npz")
        if os.path.exists(dst):
            continue
        path = os.path.join(clips_root, rel)
        if not os.path.exists(path):
            continue
        rng = np.random.RandomState(seed + abs(hash(rel)) % 1000)
        cap = cv2.VideoCapture(path)
        feats, i = [], 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % 3 == 0 and i < 150:
                small = cv2.cvtColor(cv2.resize(degrade(img, rng), (480, 270)), cv2.COLOR_BGR2RGB)
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                  data=np.ascontiguousarray(small)))
                feats.append(frame_features(result))
            i += 1
        cap.release()
        if len(feats) >= 4:
            np.savez_compressed(dst, feats=np.stack(feats).astype(np.float32))


def load_weights(path):
    raw = json.load(open(path))
    return {k: np.frombuffer(base64.b64decode(v), dtype=np.float32) for k, v in raw["weights"].items()}


def predict(weights, seq):
    def conv(x, w, b, c_in, steps, c_out):
        pad = np.zeros((c_in, steps + 2), dtype=np.float32)
        pad[:, 1:steps + 1] = x.reshape(c_in, steps)
        out = np.zeros((c_out, steps), dtype=np.float32)
        for o in range(c_out):
            kernel = w[o * c_in * 3:(o + 1) * c_in * 3].reshape(c_in, 3)
            acc = np.zeros(steps, dtype=np.float32)
            for tap in range(3):
                acc += pad[:, tap:tap + steps].T @ kernel[:, tap]
            out[o] = acc + b[o]
        return np.maximum(out, 0)

    h = conv(seq.T, weights["c1"], weights["b1"], 128, T, 96)
    h = conv(h, weights["c2"], weights["b2"], 96, T, 96)
    h = conv(h, weights["c3"], weights["b3"], 96, T, 128)
    feat = np.concatenate([h.mean(1), h.max(1)])
    return int((weights["fc_w"].reshape(len(CLASSES), 256) @ feat + weights["fc_b"]).argmax())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=os.path.expanduser("~/clips"))
    ap.add_argument("--cache", default=os.path.expanduser("~/webcam_feat"))
    ap.add_argument("--per-sign", type=int, default=5)
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()

    build_cache(args.clips, args.cache, args.per_sign)
    files = sorted(glob.glob(os.path.join(args.cache, "*.npz")))
    if not files:
        print("no probe clips; run again with the clips downloaded")
        return
    loaded = [(os.path.basename(p), load_weights(p)) for p in args.models]
    hits = {name: 0 for name, _ in loaded}
    for path in files:
        true = CLASSES.index(os.path.basename(path).split("__")[0])
        feats = np.load(path)["feats"]
        seq = feats[np.linspace(0, len(feats) - 1, T).astype(int)]
        for name, weights in loaded:
            hits[name] += predict(weights, seq) == true
    print(f"webcam-degraded probe, {len(files)} clips")
    for name, _ in loaded:
        print(f"  {name:24s} {hits[name]:3d}/{len(files)}  {100*hits[name]/len(files):.1f}%")


if __name__ == "__main__":
    main()
