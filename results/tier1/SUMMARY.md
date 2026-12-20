# Tier 1 results: Open Images V7 test (2,610 gender-verified images)

Thresholds tuned for best F1 per class on the validation split (821 images), applied unchanged to test.
P / R = precision / recall at that operating point. *Person AP50* ignores gender (did we find the person?).
*Wrong gender* and *Unsure* are shares of detected people. Time = Python/PyTorch on Apple M4, per image,
excluding stages that are cached (two-stage models: person detector ~58 ms and face detector are extra).

| Model | Approach | Weights license | Shippable | Man AP50 | Woman AP50 | Man P / R | Woman P / R | Person AP50 | Wrong gender % | Unsure % | ms/img |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dfine-s@800+pe-tinyclip39m_ft4 | body (ours) | Apache-2.0 | yes | 82.6 | 80.0 | 86.2 / 74.5 | 84.4 / 74.0 | 89.5 | 6.3 | 0.0 | 200 |
| dfine-s+pe-tinyclip39m_ft4 | body (ours) | Apache-2.0 | yes | 82.8 | 78.9 | 84.7 / 76.2 | 85.3 / 73.2 | 89.1 | 6.6 | 0.0 | 158 |
| rfdetr-medium+siglip2-zeroshot | zero-shot body | Apache-2.0 | yes | 78.8 | 80.6 | 87.8 / 74.4 | 79.1 / 76.5 | 90.6 | 8.8 | 0.0 | 205 |
| rfdetr-medium+pe-tinyclip39m_mlp | body (ours) | Apache-2.0 | yes | 78.9 | 79.0 | 86.2 / 73.2 | 81.1 / 75.8 | 90.4 | 9.0 | 0.0 | 94 |
| dfine-s+pe-tinyclip39m_mlp | body (ours) | Apache-2.0 | yes | 78.4 | 78.2 | 87.4 / 68.7 | 81.7 / 74.2 | 88.7 | 7.8 | 0.0 | 149 |
| dfine-n+siglip2-zeroshot | zero-shot body | Apache-2.0 | yes | 77.2 | 78.3 | 85.9 / 71.5 | 81.4 / 72.4 | 86.1 | 7.3 | 0.0 | 523 |
| yolov8x-oiv7 | one-stage | AGPL-3.0 | no | 79.8 | 75.0 | 86.6 / 80.1 | 91.3 / 74.9 | 91.4 | 5.4 | 7.7 | 198 |
| dfine-n+pe-tinyclip39m_mlp | body (ours) | Apache-2.0 | yes | 76.1 | 76.5 | 80.7 / 72.0 | 82.3 / 70.9 | 85.9 | 8.2 | 0.0 | 229 |
| yolov8s-oiv7 | one-stage | AGPL-3.0 | no | 75.4 | 68.1 | 84.8 / 74.5 | 81.3 / 71.9 | 89.1 | 9.6 | 6.1 | 25 |
| dfine-n+pe-tinyclip8m_ft6 | body (ours) | Apache-2.0 | yes | 70.5 | 69.6 | 76.6 / 68.5 | 72.0 / 69.9 | 85.7 | 14.4 | 0.0 | 51 |
| rfdetr-medium+pe-tinyclip8m_mlp | body (ours) | Apache-2.0 | yes | 68.1 | 70.0 | 81.5 / 64.1 | 72.6 / 69.5 | 90.2 | 17.4 | 0.0 | 95 |
| dfine-n+pe-tinyclip8m_mlp | body (ours) | Apache-2.0 | yes | 65.1 | 68.2 | 78.9 / 60.9 | 69.8 / 68.7 | 85.4 | 17.0 | 0.0 | 220 |
| rfdetr-medium+fairface-res34 | face | CC BY 4.0 | yes | 56.9 | 42.8 | 73.4 / 63.6 | 80.9 / 46.4 | 89.0 | 15.3 | 26.1 | 64 |
| rfdetr-medium+openvino-0238 | body | Apache-2.0 | yes | 27.2 | 46.1 | 66.6 / 30.2 | 49.5 / 67.1 | 89.6 | 41.3 | 0.0 | 24 |
