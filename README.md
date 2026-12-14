# Hasta

Indian Sign Language recognition in the browser. Hold a sign up to the webcam and the page names it, or use practice mode to drill the 24 signs and get a score.

Live: https://mithunsidhaarth.github.io/hasta/

## What it does

- **Live** reads your hands from the webcam and shows the sign it recognises with a confidence.
- **Practice** gives you a sign to make, captures a short clip, and scores you against the model.
- Everything runs in the browser tab. No server, no upload, no API key.

## How it works

1. MediaPipe's hand landmarker turns each frame into 21 points per hand.
2. Each frame becomes 128 numbers: two hands, wrist at the origin, scaled so distance from the camera does not matter, plus a flag per hand.
3. 18 frames make one clip.
4. A small temporal network reads the clip: three 1-D convolutions over time, average and max pooling, then a linear layer over the 24 signs.
5. The trained weights ship as `models/model.json` (about 500 KB) and the forward pass is plain JavaScript in `app.js`.

## Results

Trained on 315 clips, validated on 67, tested on 73 held-out clips from the same 24 signs.

| | |
|---|---|
| Held-out top-1 accuracy | 89.0% |
| Validation accuracy | 92.5% |
| Train accuracy | 100% |
| Epochs | 150 |
| Hardware | one CPU core |

The train number reaching 100% is overfitting; the held-out number is the one that counts. The test set is small, and the same signers appear in both halves of the data, so expect lower accuracy on a new person signing to a laptop camera.

## Data

Indian Sign Language Dictionary clips published by ISLRTC on [data.gov.in](https://www.data.gov.in/catalog/indian-sign-language-dictionary), mirrored publicly on Hugging Face as `GiaKietCP/Indian-Sign-Language`. 456 clips were used, 20 per sign, 24 signs.

The signs: Hello, Thank you, Good morning, Mother, Father, Brother, Sister, Friend, Teacher, Doctor, Police, Book, Pen, Car, Bus, Train, Cat, Dog, Bird, Fish, Tea, Money, Happy, Red.

## Run it locally

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000. The camera needs `localhost` or https.

## Files

```
index.html   markup
styles.css   styling
app.js       camera, landmarks, inference, UI
models/      trained weights and the hand landmarker model
```
