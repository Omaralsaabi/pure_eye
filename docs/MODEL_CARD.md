# Model card: pure_eye v0.2 (man / woman detection in video)

## What it does
Finds people in images or video frames and labels each one **man** or **woman** by
*perceived gender presentation* (how the person appears), with a confidence. In video,
labels are smoothed per tracked person. It does **not** infer anyone's gender identity, and
it should not be used to make decisions about individuals.

## Components
| Part | Model | Size | License |
|---|---|---|---|
| Person detector, quality | D-FINE-S (Objects365 → COCO, person class) | 10M params, 41.8 MB ONNX FP32 | Apache-2.0 |
| Person detector, lite | D-FINE-N (COCO, person class) | 4M params, 15.5 MB ONNX FP32 | Apache-2.0 |
| Gender classifier, quality (default) | TinyCLIP ViT-39M/16 + MLP head, last 4 of 12 blocks fine-tuned | 38M params; ONNX 155 MB FP32 / 78 MB FP16 / 39 MB INT8 | MIT (original backbone) + Apache-2.0 (our weights) |
| Gender classifier, lite | TinyCLIP ViT-8M/16 + MLP head, last 6 blocks fine-tuned | 8M params; ONNX 33 MB FP32 / 17 MB FP16 / 8.7 MB INT8 | MIT + Apache-2.0 |
| Tracking + smoothing | Position matching + log-odds per person, weighted by visibility, size and certainty | – | Apache-2.0 |

Input to the classifier: the person box plus 10% padding, letterboxed (aspect kept, grey
padding) to 224×224, ImageNet-normalised (normalisation for the backbone is inside the
model). Output: P(woman). Label = woman if P ≥ 0.5, else man; the detection score times
the label's probability ranks detections.

## Training data
108,265 person crops (66,713 men / 41,552 women) from ~28,000 **Open Images V7 train**
images with human labels (Man/Boy → man, Woman/Girl → woman), plus one randomly degraded
copy of half the crops (low resolution, blur, JPEG, colour shift, partial view), for the heads. The last
blocks were then fine-tuned on 284,161 crops (those plus 175,896 new ones from ~30,000 more images,
chosen for groups and smaller figures; 49.5% women) with added occluders, tiny figures, blur and JPEG. Drawings
and crowd boxes excluded; duplicate and conflicting boxes removed.

## Evaluation (details in benchmark-report.pdf)
- **Tier 1, Open Images test (2,610 images), quality pipeline (D-FINE-S @ 800 + TinyCLIP-39M):**
  AP50 man 82.6 / woman 80.0; precision / recall man 86.2 / 74.5, woman 84.4 / 74.0;
  wrong gender among detected people 6.3%. Lite pipeline (D-FINE-N + TinyCLIP-8M): 70.5 / 69.6.
- **Tier 2, PersonPath22 street and crowd video (18 test videos), quality pipeline:**
  AP50 72.7 / 66.3 pre-processed, 70.1 / 64.5 live; per-track precision / recall man 0.70 / 0.72, woman 0.69 / 0.62.
  Lite pipeline (detector at 640 px): 59.8 / 56.4 pre-processed, 58.1 / 55.2 live.
  Foreground people (≥ 30% of frame height), pre-processed: AP50 0.92 / 0.87, precision 0.94 / 0.90.
- The gender labels of the Tier 2 videos were made by AI models (Qwen3-VL-2B and MiVOLO v2, disagreements reviewed by Claude)
  and have not been verified by a person.
- **Men and women are not equal:** on video the model is about 6 AP points better on men. Retraining widened that gap.
- **Speed (Apple M4, Chrome WebGPU):** quality ~9 FPS end to end, live (640 px) ~11 FPS, lite (416 px) ~35 FPS.
- Accuracy falls for small people (under 10% of frame height), people mostly hidden behind others, darkness,
  back views without visible hair or clothing cues, and drawings.

## Known limitations and risks
- **Binary labels.** The model outputs man or woman; it cannot represent people who
  present otherwise, and it will mislabel some people.
- **Bias.** Training data (Flickr photos in Open Images) over-represents some regions,
  ages and styles of dress. Accuracy was not measured per skin tone, age or culture;
  FACET (evaluation-only) is the recommended next audit.
- **Children** are labelled with the adult classes; accuracy on children is lower.
- **Regulation.** In the EU, biometric categorisation by inferred sensitive attributes is
  listed as high-risk (AI Act Annex III 1(b)). Get legal advice before EU distribution.

## Intended use
Content filtering and personal viewing preferences on the user's own device (e.g. a
browser extension blurring people by perceived gender), where errors are low-stakes and the
user can override. **Not** for surveillance, identification, access control, or any
decision about a person.
