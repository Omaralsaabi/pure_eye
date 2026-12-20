# Tier 2 results: PersonPath22 video, test half (18 videos)

Thresholds tuned on the dev half (best F1 per class), applied unchanged here. P / R = precision / recall.
*Raw* = each frame alone; *online* = tracked and smoothed with past frames only (live);
*offline* = smoothed over the whole track (pre-processed video). Track P / R follow D-007/D-008.
Flips = online label changes per track per minute, while the person is shown. Time = PyTorch on Apple M4 per processed frame.

| Model | License | Shippable | Raw AP50 man / woman | Online man P / R | Online woman P / R | Offline man P / R | Offline woman P / R | Track man P / R | Track woman P / R | Flips | ms/frame |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dfine-s@800+pe-tinyclip39m_ft4 | Apache-2.0 | yes | 69.1 / 63.2 | 83.9 / 61.8 | 80.0 / 59.5 | 83.6 / 64.2 | 81.3 / 60.3 | 70.1 / 72.4 | 69.1 / 62.1 | 2.31 | 552 |
| dfine-s+pe-tinyclip39m_ft4 | Apache-2.0 | yes | 67.1 / 62.1 | 82.1 / 61.5 | 80.4 / 57.8 | 82.6 / 62.6 | 79.3 / 59.5 | 69.1 / 72.9 | 65.0 / 60.5 | 2.51 | 594 |
| dfine-s+pe-tinyclip39m_mlp | Apache-2.0 | yes | 63.9 / 62.7 | 83.2 / 58.9 | 79.6 / 58.3 | 84.4 / 60.0 | 80.1 / 59.8 | 72.1 / 68.5 | 64.8 / 62.5 | 2.52 | 537 |
| rfdetr-medium+siglip2-zeroshot | Apache-2.0 | yes | 61.7 / 61.2 | 82.5 / 59.1 | 76.5 / 58.4 | 82.7 / 60.3 | 77.8 / 59.2 | 72.1 / 68.5 | 64.5 / 61.3 | 4.54 | 789 |
| dfine-n+pe-tinyclip39m_mlp | Apache-2.0 | yes | 57.4 / 56.0 | 82.6 / 50.6 | 73.0 / 52.2 | 84.3 / 49.5 | 76.0 / 51.4 | 75.1 / 55.2 | 67.3 / 51.6 | 2.96 | 621 |
| yolov8x-oiv7 | AGPL-3.0 | no | 41.9 / 36.4 | 73.2 / 49.3 | 77.4 / 45.5 | 70.2 / 56.7 | 75.8 / 50.2 | 56.1 / 65.5 | 60.8 / 59.8 | 3.96 | 82 |
| dfine-n+pe-tinyclip8m_ft6 | Apache-2.0 | yes | 54.8 / 52.5 | 79.3 / 49.8 | 72.6 / 50.1 | 79.6 / 50.7 | 72.7 / 50.1 | 69.2 / 55.7 | 64.6 / 50.8 | 3.69 | 194 |
| dfine-n+pe-tinyclip8m_mlp | Apache-2.0 | yes | 49.3 / 48.0 | 78.7 / 44.2 | 68.7 / 46.8 | 76.9 / 46.8 | 69.4 / 47.8 | 64.3 / 52.7 | 59.7 / 47.7 | 4.23 | 175 |
| yolov8s-oiv7 | AGPL-3.0 | no | 31.8 / 24.0 | 62.1 / 41.6 | 76.7 / 30.2 | 63.0 / 47.3 | 77.5 / 32.2 | 47.4 / 57.1 | 62.6 / 41.4 | 4.88 | 27 |
| rfdetr-medium+fairface-res34 | CC BY 4.0 | yes | 28.4 / 8.6 | 53.0 / 46.0 | 66.4 / 10.6 | 52.7 / 50.5 | 62.9 / 12.1 | 51.4 / 68.5 | 50.2 / 15.6 | 4.90 | 105 |
