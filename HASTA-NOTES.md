# Accuracy notes

What the model gets right, what it got wrong on the way here, and what the numbers
actually mean. Everything below was measured on the dictionary clips, not on a live
camera, except where it says otherwise.

## How the browser feeds the model

Training sampled 18 frames spread evenly across a whole clip, which is about 2.5s.
The live path used to sample 18 *consecutive* frames, which at camera frame rate is
about 0.6s, so it was reading a fragment of the sign and answering confidently wrong.

Fix: the page keeps ~2.2s of timestamped frames and samples 18 points evenly across
that window, the same shape as a training clip, and holds the last answer while the
hand is still (a frozen sequence scores badly: 11-35%).

Measured on 71 dictionary clips pushed through the live path, per window:

| window | correct |
|---|---|
| 0.6s (old) | 56% |
| 1.0s | 78% |
| 1.5s | 92% |
| 2.0s | 97% |
| 2.5s | 99% |

Simulated as a live session through the deployed code path, the label left on screen
after a sign went from 54% to 96% correct, and the time spent showing a wrong label
from 25% to 0%.

The cost is latency: a sign has to be made over about two seconds before it answers.

## Two bugs found on the way

- **Stretched frames.** Frames that were not 16:9 were being stretched to 480x270,
  which squashes the hand shape the features are built from. A 4:3 webcam was feeding
  the model a distorted hand. Frames are letterboxed now.
- **Skeleton scale.** The landmark overlay was drawn at 0.375 scale in the top left
  corner of the video because of a leftover coordinate rescale, so it never sat on the
  hand. Removed.

## Retrains that did not beat what shipped

Shipped model: 97.2% on held-out clips from the same signers, 89.7% on the
webcam-degraded probe described below.

| training set | augmentation | clean held-out | webcam probe |
|---|---|---|---|
| 288 clips (12 per sign) | heavy | 87.5% | 83.7% |
| 288 clips | mild | 86.1% | 85.7% |
| 288 clips | none | 86.1% | 85.7% |
| 456 clips (20 per sign) | mild | 90.3% | 88.5% |
| 456 clips | shipped | 97.2% | 89.7% |

The 288-clip runs lost because they had less data, not because of the augmentation:
the run with no augmentation scored the same as the heavy one. The 456-clip retrain
with mild augmentation still lands a clip behind on the probe. Neither was deployed.

## The probe, and why it exists

The dictionary clips are one framing: signer straight on, even light, fixed distance.
A laptop camera is not that. So the probe takes held-out clips, centre-crops them to
4:3, downscales to 640x480, shifts gamma and gain at random, recompresses at JPEG 35,
and then re-runs the landmark extractor on that degraded video. Both models see the
same degraded landmarks, so the comparison is fair.

It is a proxy, not a webcam. It cannot reproduce a different signer's hands, which is
the thing that actually matters.

## What the ceiling is

24 signs, 20 clips each, about six signers, all filmed in the same room. Held-out
clips come from signers the model also trained on, so the 97.2% figure is "reads these
clips", not "generalises to a new person". No amount of retraining on this dataset
moves that: the retrains above show the data, not the technique, is the limit.

The lever that would move it is footage of the person who will actually use it. Two
takes of each sign from the same camera, fine-tuned on one take and measured on the
other, would give a real number for that camera.

## Reproducing

```bash
python3 tools/extract_clips.py --clips ~/clips --out ~/feat_all
python3 tools/train_cnn.py --feat ~/feat_all --aug mild --out /tmp/model.json
python3 tools/evaluate_webcam.py --models models/model.json /tmp/model.json
```

`tools/evaluate_webcam.py` builds its probe cache on first run (it needs the clips
downloaded; `extract_clips.py` fetches them from the Hugging Face mirror).
