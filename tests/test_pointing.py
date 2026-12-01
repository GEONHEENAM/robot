"""final/pointing.py 판정 로직 시험 (카메라·mediapipe 없이).

final/vision.py 와 src/vision 패키지 이름이 겹치므로 sys.path를 건드리지 않고
파일 경로로 불러온다.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_PATH = Path(__file__).resolve().parents[1] / "final" / "pointing.py"
_spec = importlib.util.spec_from_file_location("final_pointing", _PATH)
pointing = importlib.util.module_from_spec(_spec)
sys.modules["final_pointing"] = pointing
_spec.loader.exec_module(pointing)

ONE, TWO, OPEN = pointing.POINT, pointing.CONFIRM_SIGN, pointing.CANCEL_SIGN
DT = 0.1


def stick(idx, a, b, width=10.0):
    a, b = np.array(a, float), np.array(b, float)
    c = (a + b) / 2
    box = np.array([a + (0, -5), b + (0, -5), b + (0, 5), a + (0, 5)])
    return SimpleNamespace(
        idx=idx,
        end_a_px=tuple(a),
        end_b_px=tuple(b),
        width_px=width,
        center_px=tuple(c),
        box_px=box,
    )


S1 = stick(1, (100, 100), (300, 100))
S2 = stick(2, (100, 200), (300, 200))
STICKS = [S1, S2]


def run(sel, frames, t0=0.0, allowed=True):
    """frames: [(label, tip, 초)...] → 발생한 (시각, 이벤트) 목록"""
    events, t = [], t0
    for label, tip, dur in frames:
        end = t + dur
        while t < end - 1e-9:
            ev = sel.update(label, tip, STICKS, t, allowed)
            if ev:
                events.append((round(t, 2), ev))
            t += DT
    return events, t


def test_hit_on_stick():
    h = pointing.hit_test((200, 104), STICKS)
    assert h.stick is S1 and not h.ambiguous


def test_hit_far_is_none():
    assert pointing.hit_test((200, 400), STICKS).stick is None


def test_hit_between_two_sticks_is_ambiguous():
    close = [stick(1, (100, 100), (300, 100)), stick(2, (100, 130), (300, 130))]
    h = pointing.hit_test((200, 115), close)
    assert h.stick is None and h.ambiguous


def test_select_after_three_seconds_not_before():
    sel = pointing.PointSelector(dwell_s=3.0)
    ev, _ = run(sel, [(ONE, (200, 100), 2.8)])
    assert ev == []
    ev, _ = run(sel, [(ONE, (200, 100), 0.5)], t0=2.8)
    assert len(ev) == 1 and ev[0][1] == ("selected", S1)
    assert sel.state == pointing.CONFIRM


def test_short_flicker_keeps_timer_long_loss_resets():
    sel = pointing.PointSelector(dwell_s=3.0, grace_s=0.5)
    ev, _ = run(sel, [(ONE, (200, 100), 1.5), ("UNKNOWN", None, 0.3), (ONE, (200, 100), 1.5)])
    assert [e[1][0] for e in ev] == ["selected"]

    sel = pointing.PointSelector(dwell_s=3.0, grace_s=0.5)
    ev, _ = run(sel, [(ONE, (200, 100), 1.5), (None, None, 1.0), (ONE, (200, 100), 2.5)])
    assert ev == []  # 손이 1초 사라져서 처음부터 다시 → 2.5초로는 부족


def test_moving_to_other_stick_restarts():
    sel = pointing.PointSelector(dwell_s=3.0)
    ev, _ = run(sel, [(ONE, (200, 100), 2.0), (ONE, (200, 200), 2.5)])
    assert ev == []
    assert sel.candidate is S2


def test_not_allowed_never_selects():
    sel = pointing.PointSelector(dwell_s=3.0)
    ev, _ = run(sel, [(ONE, (200, 100), 5.0)], allowed=False)
    assert ev == [] and sel.state == pointing.IDLE


def test_confirm_then_wait_for_hand_clear():
    sel = pointing.PointSelector(dwell_s=3.0, hold_s=1.0, clear_s=1.5)
    ev, t = run(sel, [(ONE, (200, 100), 3.1), (TWO, None, 1.2)])
    kinds = [e[1][0] for e in ev]
    assert kinds == ["selected", "confirmed"]
    assert sel.state == pointing.WAIT
    # 손이 잠깐 빠졌다가 다시 들어오면 처음부터
    ev, t = run(sel, [(None, None, 1.0), ("FIST", None, 0.2)], t0=t)
    assert ev == []
    ev, t = run(sel, [(None, None, 1.7)], t0=t)
    assert [e[1][0] for e in ev] == ["clear"]
    assert sel.state == pointing.LOCKED


def test_palm_cancels():
    sel = pointing.PointSelector(dwell_s=3.0, hold_s=1.0)
    ev, _ = run(sel, [(ONE, (200, 100), 3.1), (OPEN, None, 1.2)])
    assert [e[1][0] for e in ev] == ["selected", "cancelled"]
    assert sel.state == pointing.LOCKED


def test_confirm_timeout():
    sel = pointing.PointSelector(dwell_s=3.0, confirm_timeout_s=5.0)
    ev, _ = run(sel, [(ONE, (200, 100), 3.1), ("FIST", None, 5.5)])
    assert ev[-1][1] == ("timeout", pointing.CONFIRM)


def test_locked_until_hand_lowered():
    sel = pointing.PointSelector(dwell_s=3.0, release_s=1.0)
    sel.lock(0.0)
    ev, t = run(sel, [(ONE, (200, 100), 5.0)])
    assert ev == [] and sel.state == pointing.LOCKED
    ev, t = run(sel, [(None, None, 1.2), (ONE, (200, 100), 3.2)], t0=t)
    assert [e[1][0] for e in ev] == ["selected"]


def test_ambiguous_reported_once():
    close = [stick(1, (100, 100), (300, 100)), stick(2, (100, 130), (300, 130))]
    sel = pointing.PointSelector()
    events = []
    t = 0.0
    while t < 4.0:
        ev = sel.update(ONE, (200, 115), close, t)
        if ev:
            events.append(ev)
        t += DT
    assert events == [("ambiguous", None)]
