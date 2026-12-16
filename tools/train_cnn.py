"""Train the temporal CNN that ships as models/model.json.

Reads the .npz features written by extract_clips.py, builds one 18 x 128 sample per
clip, trains with augmentation, reports held-out accuracy, and writes the weights in
the format app.js expects (batch norm folded into the convolutions, base64 float32).

    python3 tools/train_cnn.py --feat ~/feat_all --out models/model.json --aug mild

Augmentation is what stands between a model that reads the dictionary clips and one
that reads a webcam: mirror, time warp, dropped frames, small rotations, scale and
position jitter, landmark noise, a dropped hand, a masked stretch of time.
"""

import argparse
import base64
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["Hello", "Thank_you", "Good_morning", "Mother", "Father", "Brother", "Sister",
           "Friend", "Teacher", "Doctor", "Police", "Book", "Pen", "Car", "Bus", "Train",
           "Cat", "Dog", "Bird", "Fish", "Tea", "Money", "Happy", "Red"]
T, DIM = 18, 128

AUG = {
    "strong": dict(timewarp=0.6, drop=0.3, rot=0.20, scale=0.6, sc=0.15, shift=0.10, jit=0.012),
    "mild":   dict(timewarp=0.3, drop=0.2, rot=0.06, scale=0.3, sc=0.06, shift=0.04, jit=0.006),
    "none":   dict(timewarp=0.0, drop=0.0, rot=0.0, scale=0.0, sc=0.0, shift=0.0, jit=0.0),
}


class TemporalCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.c1 = nn.Conv1d(DIM, 96, 3, padding=1); self.b1 = nn.BatchNorm1d(96)
        self.c2 = nn.Conv1d(96, 96, 3, padding=1); self.b2 = nn.BatchNorm1d(96)
        self.c3 = nn.Conv1d(96, 128, 3, padding=1); self.b3 = nn.BatchNorm1d(128)
        self.drop = nn.Dropout(0.35)
        self.fc = nn.Linear(256, n_classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.relu(self.b1(self.c1(x)))
        x = F.relu(self.b2(self.c2(x)))
        x = F.relu(self.b3(self.c3(x)))
        x = torch.cat([x.mean(2), x.max(2).values], 1)
        return self.fc(self.drop(x))


def load(feat_dir):
    X, y, names = [], [], []
    for path in sorted(glob.glob(os.path.join(feat_dir, "*.npz"))):
        rel = os.path.basename(path)[:-4].replace("__", "/")
        feats = np.load(path)["feats"]
        if len(feats) < 4:
            continue
        idx = np.linspace(0, len(feats) - 1, T).astype(int)
        X.append(feats[idx])
        y.append(CLASSES.index(rel.split("/")[0]))
        names.append(rel)
    return np.stack(X).astype(np.float32), np.array(y), names


def split(y, seed=0):
    rng = np.random.RandomState(seed)
    train, val, test = [], [], []
    for c in range(len(CLASSES)):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_train, n_val = int(n * 0.7), int(n * 0.15)
        train += list(idx[:n_train])
        val += list(idx[n_train:n_train + n_val])
        test += list(idx[n_train + n_val:])
    return train, val, test


def augment(b, k):
    b = b.copy()
    if np.random.rand() < 0.5:                                  # mirror, hands swap
        m = b.copy()
        m[:, :63] = b[:, 63:126]; m[:, 63:126] = b[:, :63]
        m[:, 126] = b[:, 127]; m[:, 127] = b[:, 126]
        for hand in (0, 1):
            m[:, hand * 63:(hand + 1) * 63:3] *= -1
        b = m
    if np.random.rand() < k["timewarp"]:                        # faster or slower take
        keep = np.sort(np.random.choice(T, size=np.random.randint(T - 5, T + 1), replace=False))
        b = b[keep][np.linspace(0, len(keep) - 1, T).astype(int)]
    if np.random.rand() < k["drop"]:                            # stuttered camera
        for _ in range(np.random.randint(1, 3)):
            i = np.random.randint(1, T - 1)
            b[i] = b[i - 1]
    if k["rot"] and np.random.rand() < 0.5:                     # camera not level
        th = np.random.uniform(-k["rot"], k["rot"])
        c, s = np.cos(th), np.sin(th)
        for hand in (0, 1):
            x = b[:, hand * 63:(hand + 1) * 63:3].copy()
            y = b[:, hand * 63 + 1:(hand + 1) * 63:3].copy()
            b[:, hand * 63:(hand + 1) * 63:3] = c * x - s * y
            b[:, hand * 63 + 1:(hand + 1) * 63:3] = s * x + c * y
    if np.random.rand() < k["scale"]:                           # distance from camera
        b[:, :126] *= np.random.uniform(1 - k["sc"], 1 + k["sc"])
        b[:, :126:3] += np.random.uniform(-k["shift"], k["shift"])
        b[:, 1:126:3] += np.random.uniform(-k["shift"], k["shift"])
    if np.random.rand() < 0.5:                                  # landmark noise
        b[:, :126] += np.random.normal(0, k["jit"], b[:, :126].shape).astype(np.float32)
    if np.random.rand() < 0.3:                                  # a hand leaves frame
        hand = np.random.randint(0, 2)
        b[:, hand * 63:(hand + 1) * 63] = 0
        b[:, 126 + hand] = 0
    if np.random.rand() < 0.3:                                  # a gap in the middle
        s0 = np.random.randint(0, T - 3)
        b[s0:s0 + 3] = 0
    return b


def fold_bn(conv, bn):
    w = conv.weight.detach().numpy()
    b = conv.bias.detach().numpy()
    gamma = bn.weight.detach().numpy()
    beta = bn.bias.detach().numpy()
    mean = bn.running_mean.numpy()
    var = bn.running_var.numpy()
    s = gamma / np.sqrt(var + 1e-5)
    return (w * s[:, None, None]).reshape(-1).astype(np.float32), ((b - mean) * s + beta).astype(np.float32)


def export(model, X, y, path):
    c1, b1 = fold_bn(model.c1, model.b1)
    c2, b2 = fold_bn(model.c2, model.b2)
    c3, b3 = fold_bn(model.c3, model.b3)
    weights = {
        "c1": c1, "b1": b1, "c2": c2, "b2": b2, "c3": c3, "b3": b3,
        "fc_w": model.fc.weight.detach().numpy().reshape(-1).astype(np.float32),
        "fc_b": model.fc.bias.detach().numpy().astype(np.float32),
    }
    enc = {k: base64.b64encode(np.ascontiguousarray(v).tobytes()).decode() for k, v in weights.items()}
    demo = []
    for c in range(len(CLASSES)):
        i = int(np.where(y == c)[0][0])
        demo.append({"label": CLASSES[c],
                     "seq": base64.b64encode(np.ascontiguousarray(X[i]).tobytes()).decode()})
    json.dump({"classes": CLASSES, "weights": enc, "demo": demo}, open(path, "w"))
    print("wrote", path, os.path.getsize(path), "bytes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default=os.path.expanduser("~/feat_all"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "models", "model.json"))
    ap.add_argument("--aug", default="mild", choices=sorted(AUG))
    ap.add_argument("--epochs", type=int, default=250)
    args = ap.parse_args()

    X, y, _ = load(args.feat)
    train, val, test = split(y)
    print(f"{len(y)} clips, {len(train)} train / {len(val)} val / {len(test)} held out")

    torch.manual_seed(0); np.random.seed(0)
    model = TemporalCNN(len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = (len(train) + 31) // 32
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=args.epochs * steps)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    k = AUG[args.aug]

    for epoch in range(args.epochs):
        model.train()
        perm = np.random.permutation(train)
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            xb = torch.tensor(np.stack([augment(X[j], k) for j in idx]))
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yt[idx], label_smoothing=0.05)
            loss.backward()
            opt.step()
            sched.step()

    model.eval()
    with torch.no_grad():
        acc = (model(Xt[test]).argmax(1) == yt[test]).float().mean().item()
        tr_acc = (model(Xt[train]).argmax(1) == yt[train]).float().mean().item()
    print(f"held-out {acc*100:.1f}%  train {tr_acc*100:.1f}%  ({len(test)} clips, same signers)")
    export(model, X, y, args.out)


if __name__ == "__main__":
    main()
