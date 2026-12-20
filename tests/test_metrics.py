import math

from pure_eye.metrics.detection import confusion_at, evaluate, match_class, summarize_class


def _gt(anns):
    return {
        "images": [{"id": "a", "width": 100, "height": 100}, {"id": "b", "width": 100, "height": 100}],
        "annotations": [
            {"image_id": i, "bbox": b, "label": l, "attrs": attrs or {}} for i, b, l, attrs in anns
        ],
    }


GT = _gt(
    [
        ("a", [0, 0, 40, 80], "man", None),
        ("a", [50, 0, 90, 80], "woman", None),
        ("b", [10, 10, 50, 90], "woman", None),
        ("b", [60, 10, 95, 90], "ignore", None),  # unknown gender
    ]
)


def test_perfect():
    preds = {
        "a": [[0, 0, 40, 80, "man", 0.9], [50, 0, 90, 80, "woman", 0.8]],
        "b": [[10, 10, 50, 90, "woman", 0.7]],
    }
    r = evaluate(GT, preds, slices=["all"])
    for c in ("man", "woman"):
        assert math.isclose(r["classes"][c]["AP50"], 1.0)
        assert r["classes"][c]["P"] == 1.0 and r["classes"][c]["R"] == 1.0


def test_ignore_region_not_fp():
    preds = {"b": [[10, 10, 50, 90, "woman", 0.7], [60, 10, 95, 90, "woman", 0.95]]}
    s = summarize_class(match_class(GT, preds, "woman"), 0.5)
    assert s["fp"] == 0 and s["P"] == 1.0 and s["R"] == 0.5


def test_wrong_gender_is_confusion():
    preds = {"a": [[0, 0, 40, 80, "woman", 0.9]]}
    s = summarize_class(match_class(GT, preds, "woman"), 0.5)
    assert s["confusion"] == 1 and s["P"] == 0.0
    c = confusion_at(GT, preds, {"man": 0.5, "woman": 0.5, "person": 0.5})
    assert c["matrix"]["man"]["woman"] == 1 and c["matrix"]["woman"]["missed"] == 2


def test_unsure_counts_as_detected_not_correct():
    preds = {"a": [[0, 0, 40, 80, "person", 0.9]]}
    c = confusion_at(GT, preds, {"man": 0.5, "woman": 0.5, "person": 0.5})
    assert c["matrix"]["man"]["person"] == 1
    assert c["man"]["detected_rate"] == 1.0 and c["man"]["correct_rate"] == 0.0


def test_duplicate_is_fp():
    preds = {"a": [[0, 0, 40, 80, "man", 0.9], [1, 1, 40, 80, "man", 0.8]]}
    s = summarize_class(match_class(GT, preds, "man"), 0.5)
    assert s["dup"] == 1 and s["P"] == 0.5 and s["R"] == 1.0
