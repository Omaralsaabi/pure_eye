# Tier 2 labels (PersonPath22 gender labels per track)

`labels.json`: `{video: {track: {label: man | woman | unsure, how, hmax}}}`. `how` says where the label
came from: agreement of Qwen3-VL-2B and MiVOLO v2, Claude's review of the rest, or too small to judge. `review_verdicts.json` holds Claude's visual review. Copy these
files to `data/tier2/` (and `test_videos.csv` to `data/personpath22/`) to score video runs.

Machine-made labels of *perceived gender presentation*, spot-checked by Claude, **not verified by a human**.
No video or image is included. Derived from PersonPath22 (Amazon), so **CC BY-NC 4.0: evaluation only**,
unlike the Apache-2.0 code in this repository.
