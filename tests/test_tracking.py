from pure_eye.video.tracking import GenderTracker


def _people(t):
    # two people walking right; person A is a woman with one bad frame, B a man
    a = (10 + 5 * t, 10, 60 + 5 * t, 150, 0.9, 0.9 if t != 3 else 0.2)
    b = (300 - 5 * t, 20, 350 - 5 * t, 160, 0.8, 0.1)
    return [a, b]


def test_online_smoothing_survives_one_bad_frame():
    tr = GenderTracker(fps=10)
    labels = {}
    for t in range(8):
        for r in tr.update(t, _people(t)):
            labels.setdefault(r[6], []).append(r[7])
    seqs = sorted(labels.values(), key=lambda s: s[0])
    # every track keeps one label through the bad frame at t=3
    assert all(len(set(s)) == 1 for s in seqs), seqs
    assert {s[0] for s in seqs} == {"man", "woman"}


def test_offline_uses_whole_track():
    tr = GenderTracker(fps=10)
    for t in range(8):
        tr.update(t, _people(t))
    off = tr.offline()
    last = off[7]
    assert {r[10] for r in last} == {"man", "woman"}
    assert all(r[11] > 0 for r in last)


def test_faceless_people_stay_unsure():
    tr = GenderTracker(fps=10)
    for t in range(4):
        rows = tr.update(t, [(10, 10, 60, 150, 0.9, None)])
    assert rows and rows[0][7] == "person"


def test_refresh_mode_classifies_sparingly():
    tr = GenderTracker(fps=10)
    calls = []

    def classify(img, boxes):
        calls.append(len(boxes))
        return [0.9 if b[0] < 200 else 0.1 for b in boxes]

    for t in range(12):
        rows = tr.update_refresh(t, None, [list(p[:5]) for p in _people(t)], classify, every=5)
    assert sum(calls) <= 8  # 2 tracks x (first + every 5th frame), not 2 x 12
    assert {r[7] for r in rows} == {"man", "woman"}


def test_every_detection_is_kept_and_weak_ones_too():
    tr = GenderTracker(fps=10)
    rows = tr.update(0, [(10, 10, 60, 150, 0.9, 0.9), (300, 10, 340, 150, 0.16, 0.2)])
    assert [r[7] for r in rows] == ["woman", "man"]


def test_duplicate_boxes_are_merged():
    tr = GenderTracker(fps=10)
    rows = tr.update(0, [(10, 10, 60, 150, 0.9, 0.9), (10, 10, 61, 150, 0.5, 0.2)])
    assert len(rows) == 1 and rows[0][7] == "woman"


def test_hidden_frames_count_less():
    # a man walks behind a nearer woman; his crop then shows mostly her
    tr = GenderTracker(fps=10)
    man = (100, 10, 150, 140, 0.8)
    tr.update(0, [(*man, 0.1), (300, 20, 360, 200, 0.9, 0.95)])
    for t in (1, 2):
        rows = tr.update(t, [(*man, 0.9), (98, 20, 152, 200, 0.9, 0.95)])
    assert [r[7] for r in rows if r[:4] == list(map(float, man[:4]))] == ["man"]


def test_short_gaps_are_filled_offline_only():
    tr = GenderTracker(fps=10)
    for t in range(6):
        tr.update(t, _people(t) if t != 3 else _people(t)[:1])
    off = tr.offline()
    assert len(tr.history[3][1]) == 1  # live output is untouched
    added = [r for r in off[3] if r[8] < 0]
    assert len(added) == 1 and added[0][10] == "man"
    assert abs(added[0][0] - (300 - 5 * 3)) < 1e-6  # halfway between its neighbours
