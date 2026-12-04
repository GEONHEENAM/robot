"""final/vision.py 배경 차이 + 윤곽선 검출 시험 (합성 이미지, 카메라 없음).

final/vision.py 와 src/vision 패키지 이름이 겹치므로 파일 경로로 불러온다.
final/config.py 를 import 하므로 final 폴더를 sys.path 맨 뒤에 잠깐 붙인다
(src 쪽에 config 모듈이 없어서 충돌하지 않음).
"""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

_FINAL = Path(__file__).resolve().parents[1] / "final"
sys.path.append(str(_FINAL))
try:
    _spec = importlib.util.spec_from_file_location("final_vision", _FINAL / "vision.py")
    fv = importlib.util.module_from_spec(_spec)
    sys.modules["final_vision"] = fv
    _spec.loader.exec_module(fv)
finally:
    sys.path.remove(str(_FINAL))

H, W = 360, 640


def metal_floor():
    """은색 금속 바닥 흉내: 밝기 기울기 + 반사 띠 + 잡음 + 검정 마커 + 구멍."""
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, W, dtype=np.float32)
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    base = 150 + 30 * x[None, :] + 15 * y
    band = 40 * np.exp(-(((y - 0.8) / 0.05) ** 2))  # 아래쪽 밝은 반사 띠
    g = base + band + rng.normal(0, 2.0, (H, W))
    img = np.repeat(np.clip(g, 0, 255)[..., None], 3, axis=2).astype(np.uint8)
    for cx, cy in [(120, 100), (125, 160), (300, 90), (480, 140)]:
        cv2.rectangle(img, (cx - 10, cy - 7), (cx + 10, cy + 7), (25, 25, 25), -1)
    for u in range(20, W, 30):
        cv2.circle(img, (u, 330), 3, (60, 60, 60), -1)
    return img


def rotated_bar(img, center, length, width, angle, value):
    box = cv2.boxPoints((center, (length, width), angle)).astype(np.int32)
    cv2.fillPoly(img, [box], (value, value, value))


def scene_with_sticks(bg):
    img = bg.copy()
    rotated_bar(img, (250, 200), 90, 22, 0, 205)  # 흰 막대 (바닥보다 조금 밝음)
    rotated_bar(img, (250, 224), 90, 22, 0, 95)  # 바로 아래 붙은 쥐색 막대
    rotated_bar(img, (450, 230), 100, 22, 60, 110)  # 비스듬한 쥐색 막대
    return cv2.GaussianBlur(img, (3, 3), 0)


def add_reflection(img):
    """사람·팔이 바닥에 비친 듯한 흐릿한 밝은 얼룩과 그림자 (테두리가 흐림)."""
    f = img.astype(np.float32)
    blob = np.zeros((H, W), np.float32)
    cv2.ellipse(blob, (120, 260), (80, 20), 15, 0, 360, 1, -1)
    blob = cv2.GaussianBlur(blob, (0, 0), 10)
    shadow = np.zeros((H, W), np.float32)
    cv2.ellipse(shadow, (560, 80), (70, 16), -30, 0, 360, 1, -1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 8)
    f += 45 * blob[..., None] - 40 * shadow[..., None]
    return np.clip(f, 0, 255).astype(np.uint8)


def params(**kw):
    kw.setdefault("mode", "bg")
    kw.setdefault("min_area", 300)
    return fv.VisionParams(**kw)


def detect(frame, bg, **kw):
    det = fv.StickDetector(params(**kw), background=bg, load_background=False)
    sticks, mask = det.detect(frame)
    return det, sticks, mask


def centers(sticks):
    return sorted((round(s.center_px[0]), round(s.center_px[1])) for s in sticks)


def near(found, want, tol=6):
    return any(abs(fx - want[0]) <= tol and abs(fy - want[1]) <= tol for fx, fy in found)


def test_finds_white_and_gray_sticks_even_when_touching():
    bg = metal_floor()
    _, sticks, _ = detect(scene_with_sticks(bg), bg)
    found = centers(sticks)
    assert len(sticks) == 3, found
    for want in [(250, 200), (250, 224), (450, 230)]:
        assert near(found, want), (want, found)


def test_length_and_angle_are_close():
    bg = metal_floor()
    _, sticks, _ = detect(scene_with_sticks(bg), bg)
    diag = min(sticks, key=lambda s: abs(s.center_px[0] - 450))
    assert abs(diag.length_px - 100) < 10
    assert abs(abs(diag.angle_px) - 60) < 6


def test_static_markers_are_ignored():
    bg = metal_floor()
    _, sticks, _ = detect(bg.copy(), bg)
    assert sticks == []


def test_reflection_and_shadow_rejected_by_edge_check():
    bg = metal_floor()
    frame = add_reflection(scene_with_sticks(bg))
    _, sticks, _ = detect(frame, bg)
    assert len(sticks) == 3, centers(sticks)
    _, loose, _ = detect(frame, bg, edge_ratio=0.0)
    assert len(loose) > 3  # 윤곽선 검사를 끄면 반사·그림자가 막대로 잡힌다


def test_global_exposure_change_is_compensated():
    bg = metal_floor()
    frame = np.clip(scene_with_sticks(bg).astype(np.float32) * 1.12, 0, 255).astype(np.uint8)
    _, sticks, _ = detect(frame, bg)
    assert len(sticks) == 3


def test_no_background_returns_nothing_with_note():
    det = fv.StickDetector(params(), load_background=False)
    sticks, mask = det.detect(metal_floor())
    assert sticks == [] and mask.max() == 0
    assert "NO BACKGROUND" in det.note


def test_background_size_mismatch_note():
    bg = cv2.resize(metal_floor(), (320, 180))
    det, sticks, _ = detect(scene_with_sticks(metal_floor()), bg)
    assert sticks == [] and "SIZE" in det.note


def test_hsv_mode_still_works():
    img = np.zeros((H, W, 3), np.uint8)
    cv2.fillPoly(img, [cv2.boxPoints(((300, 180), (120, 20), 30)).astype(np.int32)], (0, 0, 255))
    det = fv.StickDetector(
        fv.VisionParams(mode="hsv", h_low=170, h_high=10, min_area=300), load_background=False
    )
    sticks, _ = det.detect(img)
    assert len(sticks) == 1


def test_average_frames():
    a = np.full((4, 4, 3), 100, np.uint8)
    b = np.full((4, 4, 3), 110, np.uint8)
    assert int(fv.average_frames([a, b])[0, 0, 0]) == 105
