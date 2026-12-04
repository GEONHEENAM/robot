"""
막대 검출 모듈 (1단계)

  StickDetector   : 프레임 → 막대 목록 (픽셀 기준 + 좌표 변환이 있으면 로봇 좌표)
                    검출 방식 2가지 (VisionParams.mode)
                    - "hsv": 색 범위. 바닥과 막대 색이 확실히 다를 때 (예: 검정 시트 위 흰 막대)
                    - "bg" : 배경 차이 + 윤곽선. 빈 바닥 사진과 비교해서 달라진 곳 중
                             테두리가 또렷하고 길쭉한 것만 막대로 본다 (금속 바닥 위 흰/회색 막대)
  PixelToRobot    : 픽셀 ↔ 로봇 XY 변환 (테이블 평면 호모그래피)
                    H.npy가 없으면 GUI 테스트용 임시 변환을 만든다 (config.ALLOW_DUMMY_HOMOGRAPHY)
  Undistorter     : (선택) 렌즈 왜곡 보정. calib/camera.npz가 있을 때만 동작
  draw_detections : 검출 결과를 프레임 위에 그린다 (GUI와 단독 실행 공용)
  open_camera     : 카메라 열기 + 해상도/초점/노출 설정

단독 실행 (kw2026 activate 후)
  python vision.py                  # config.CAMERA_INDEX 카메라
  python vision.py --camera 1       # 다른 카메라 번호
  python vision.py --image a.png    # 저장된 사진으로 테스트
  python vision.py --image a.png --bg empty.png   # 배경 차이 모드를 사진 2장으로 테스트
  키: q/ESC 종료 | m 원본/마스크 전환 | s 현재 프레임 저장 | p 파라미터 저장 | d 검출 목록 출력
      b 빈 바닥 찍기 (배경 차이 모드. 막대를 모두 치우고, 로봇은 HOME, 손은 화면 밖)

※ cv2.putText는 한글을 못 그리므로 화면 글자는 영어로 표시한다.
"""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import config
import cv2
import numpy as np


# ============================================================
# 공통 유틸
# ============================================================
def normalize_angle(deg):
    """막대는 180° 대칭이므로 각도를 -90 이상 90 미만으로 맞춘다."""
    return (deg + 90.0) % 180.0 - 90.0


def in_pick_zone(x, y):
    (x0, x1), (y0, y1) = config.PICK_X_RANGE, config.PICK_Y_RANGE
    return min(x0, x1) <= x <= max(x0, x1) and min(y0, y1) <= y <= max(y0, y1)


# ============================================================
# 검출 파라미터 (GUI 슬라이더 / 단독 실행 트랙바로 조정 → JSON 저장)
# ============================================================
@dataclass
class VisionParams:
    h_low: int = 0
    h_high: int = 179
    s_low: int = 80
    s_high: int = 255
    v_low: int = 50
    v_high: int = 255
    min_area: int = 400  # 픽셀 면적 하한 (작은 잡음 제거)
    min_aspect: float = 2.5  # 긴 변 / 짧은 변 하한 (길쭉한 것만 막대로 인정)
    blur: int = 5  # 가우시안 블러 커널 (1 이하면 끔, 짝수면 +1)
    invert: bool = False  # 마스크 반전 (예: 밝은 배경 위 어두운 막대를 V 범위로 잡을 때)
    # --- 배경 차이 모드 ---
    mode: str = "bg"  # "hsv" | "bg"
    bg_thresh: int = 18  # 밝기(Lab L, 0~255) 차이가 이보다 크면 "달라진 곳"
    color_thresh: int = 20  # 색(Lab a·b) 차이 임계 (색 있는 물체용)
    edge_ratio: float = 0.25  # 덩어리 테두리 중 '새로 생긴 윤곽선' 비율 하한. 0이면 검사 안 함

    @classmethod
    def load(cls, path=config.VISION_PARAMS_FILE):
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            names = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in data.items() if k in names})
        except (OSError, ValueError, TypeError) as e:
            print(f"[vision] 파라미터 파일을 읽지 못함 ({e}) → 기본값 사용")
            return cls()

    def save(self, path=config.VISION_PARAMS_FILE):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


# ============================================================
# 검출 결과 1개 = 막대 1개
# ============================================================
@dataclass
class Stick:
    idx: int  # 화면 왼쪽부터 1, 2, 3 ... (프레임마다 다시 매김)
    box_px: np.ndarray  # 회전 사각형 꼭짓점 4개 (픽셀)
    center_px: tuple  # (u, v)
    end_a_px: tuple  # 긴 축 양 끝 (픽셀)
    end_b_px: tuple
    length_px: float
    width_px: float
    angle_px: float  # 이미지 좌표계 긴 축 각도 (참고용)
    x: float | None = None  # 로봇 베이스 좌표 (mm). 좌표 변환이 없으면 None
    y: float | None = None
    angle: float | None = None  # 로봇 좌표계 긴 축 각도 (deg, -90~90)
    length: float | None = None  # 막대 길이 (mm)
    in_pick_zone: bool = False

    @property
    def has_robot_coords(self):
        return self.x is not None


# ============================================================
# 픽셀 ↔ 로봇 좌표 변환
# ============================================================
class PixelToRobot:
    def __init__(self, H, is_dummy=False, source=""):
        self.H = np.asarray(H, dtype=np.float64)
        self.H_inv = np.linalg.inv(self.H)
        self.is_dummy = is_dummy
        self.source = source

    @staticmethod
    def _apply(M, pts):
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(arr, M).reshape(-1, 2)

    def to_robot(self, pts):
        """픽셀 [(u, v), ...] → 로봇 [(x, y), ...]"""
        return self._apply(self.H, pts)

    def to_pixel(self, pts):
        """로봇 [(x, y), ...] → 픽셀 [(u, v), ...] (화면에 작업 영역·놓기 칸 표시용)"""
        return self._apply(self.H_inv, pts)

    @classmethod
    def from_file(cls, path=config.HOMOGRAPHY_FILE):
        p = Path(path)
        if not p.exists():
            return None
        H = np.load(p)
        if H.shape != (3, 3):
            raise ValueError(f"호모그래피 크기가 3x3이 아님: {H.shape}")
        return cls(H, is_dummy=False, source=str(p))

    @classmethod
    def dummy(cls, frame_w, frame_h):
        """캘리브레이션 전 테스트용: 화면 네 모서리를 config의 임시 범위에 대응시킨다."""
        x0, x1 = config.DUMMY_X_RANGE
        y0, y1 = config.DUMMY_Y_RANGE
        src = np.float32([[0, 0], [frame_w, 0], [frame_w, frame_h], [0, frame_h]])
        dst = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        return cls(cv2.getPerspectiveTransform(src, dst), is_dummy=True, source="임시 변환")


def load_mapper(frame_w, frame_h):
    """H.npy가 있으면 그것을, 없으면 (허용된 경우) 임시 변환을 돌려준다. 둘 다 아니면 None."""
    try:
        mapper = PixelToRobot.from_file()
        if mapper is not None:
            return mapper
    except (OSError, ValueError) as e:
        print(f"[vision] 호모그래피 파일 오류 ({e})")
    if config.ALLOW_DUMMY_HOMOGRAPHY:
        return PixelToRobot.dummy(frame_w, frame_h)
    return None


# ============================================================
# (선택) 렌즈 왜곡 보정
#   ※ 3단계 캘리브레이션도 같은 보정을 거친 프레임으로 해야 좌표가 맞는다.
# ============================================================
class Undistorter:
    def __init__(self, path=config.CAMERA_CALIB_FILE):
        self.K = self.dist = None
        self._maps = None
        p = Path(path)
        if p.exists():
            try:
                data = np.load(p)
                self.K, self.dist = data["K"], data["dist"]
            except (OSError, KeyError, ValueError) as e:
                print(f"[vision] 렌즈 보정 파일 오류 ({e}) → 보정 없이 진행")

    @property
    def enabled(self):
        return self.K is not None

    def __call__(self, frame):
        if not self.enabled:
            return frame
        h, w = frame.shape[:2]
        if self._maps is None or self._maps[0] != (w, h):
            new_k, _ = cv2.getOptimalNewCameraMatrix(self.K, self.dist, (w, h), 0)
            m1, m2 = cv2.initUndistortRectifyMap(
                self.K, self.dist, None, new_k, (w, h), cv2.CV_16SC2
            )
            self._maps = ((w, h), m1, m2)
        return cv2.remap(frame, self._maps[1], self._maps[2], cv2.INTER_LINEAR)


# ============================================================
# 막대 검출
# ============================================================
def _long_axis_ends(box):
    """회전 사각형 꼭짓점 4개 → 긴 축 양 끝점 (짧은 변의 중점 2개)."""
    d01 = np.linalg.norm(box[0] - box[1])
    d12 = np.linalg.norm(box[1] - box[2])
    if d01 >= d12:  # 0-1, 2-3이 긴 변 → 짧은 변은 1-2, 3-0
        return (box[1] + box[2]) / 2, (box[3] + box[0]) / 2
    return (box[0] + box[1]) / 2, (box[2] + box[3]) / 2


def average_frames(frames):
    """여러 프레임 평균 (빈 바닥 사진의 잡음을 줄인다)."""
    acc = np.zeros(frames[0].shape, np.float32)
    for f in frames:
        acc += f
    return np.clip(acc / len(frames), 0, 255).astype(np.uint8)


class StickDetector:
    def __init__(self, params=None, background=None, load_background=True):
        self.params = params or VisionParams.load()
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.background = None
        self._bg_cache = None  # (blur 크기, Lab, 윤곽선) - 빈 바닥 쪽 계산은 한 번만
        self.note = ""  # 화면에 띄울 경고 (빈 바닥 없음, 노출 변화 등)
        if background is not None:
            self.set_background(background)
        elif load_background and Path(config.BACKGROUND_FILE).is_file():
            img = cv2.imread(str(config.BACKGROUND_FILE))
            if img is not None:
                self.set_background(img)

    # ---------------- 빈 바닥 (배경 차이 모드) ----------------
    def set_background(self, img, save_path=None):
        self.background = img.copy()
        self._bg_cache = None
        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), img)

    def _blur(self, img):
        k = int(self.params.blur)
        if k >= 2:
            k = k if k % 2 == 1 else k + 1
            img = cv2.GaussianBlur(img, (k, k), 0)
        return img

    def _prep(self, img):
        """블러 → (Lab float, 윤곽선)."""
        img = self._blur(img)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 20, 60)
        return lab, edges

    def _bg_masks(self, frame):
        """배경 차이 → ([밝아진 곳, 어두워진 곳, 색이 바뀐 곳], 새 윤곽선, [각 마스크의 차이 크기]).
        빈 바닥이 없으면 None."""
        p = self.params
        bg = self.background
        if bg is None:
            self.note = "NO BACKGROUND - capture empty table (b / button)"
            return None
        if bg.shape != frame.shape:
            self.note = f"BACKGROUND SIZE {bg.shape[1]}x{bg.shape[0]} != FRAME - capture again"
            return None
        key = int(p.blur)
        if self._bg_cache is None or self._bg_cache[0] != key:
            lab_b, edges_b = self._prep(bg)
            # 빈 바닥에 원래 있던 윤곽선(구멍, 마커, 긁힘)은 1~2픽셀 흔들려도 지워지게 두껍게
            edges_b = cv2.dilate(edges_b, self._kernel)
            self._bg_cache = (key, lab_b, edges_b)
        _, lab_b, edges_b = self._bg_cache
        lab_f, edges_f = self._prep(frame)

        d = lab_f - lab_b
        # 노출·화이트밸런스가 화면 전체에서 바뀐 만큼은 빼 준다 (대부분 바닥이므로 중앙값)
        shift = np.median(d.reshape(-1, 3), axis=0)
        d -= shift
        self.note = (
            f"LIGHT CHANGED (dL {shift[0]:+.0f}) - capture empty table again"
            if abs(shift[0]) > 25
            else ""
        )
        dL = d[..., 0]
        dC = np.hypot(d[..., 1], d[..., 2])
        t = float(p.bg_thresh)
        masks = [
            (dL > t).astype(np.uint8) * 255,  # 밝아진 곳 (흰 막대)
            (dL < -t).astype(np.uint8) * 255,  # 어두워진 곳 (회색 막대, 그림자)
            (dC > float(p.color_thresh)).astype(np.uint8) * 255,  # 색 있는 물체
        ]
        out = []
        for m in masks:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._kernel3)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._kernel)
            out.append(m)
        new_edges = cv2.bitwise_and(edges_f, cv2.bitwise_not(edges_b))
        new_edges = cv2.dilate(new_edges, self._kernel3)
        return out, new_edges, [dL, -dL, dC]

    def _refine(self, contour, strength, t):
        """덩어리 안에서 '강한 차이의 40%'보다 약한 테두리(블러 번짐, 옅은 그림자)를 깎는다.
        → 막대 본체만 남아서 폭·길이·중심이 정확해진다.
        깎고 남은 게 원래의 절반도 안 되면(막대 일부가 반사 띠에 걸림 등) 원래 윤곽선을 쓴다."""
        x, y, w, h = cv2.boundingRect(contour)
        blob = np.zeros((h, w), np.uint8)
        cv2.drawContours(blob, [contour], -1, 255, -1, offset=(-x, -y))
        vals = strength[y : y + h, x : x + w]
        inside = vals[blob > 0]
        if inside.size == 0:
            return contour
        thr = max(t, 0.4 * float(np.percentile(inside, 95)))
        core = ((vals > thr) & (blob > 0)).astype(np.uint8) * 255
        core = cv2.morphologyEx(core, cv2.MORPH_OPEN, self._kernel3)
        cs, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            return contour
        best = max(cs, key=cv2.contourArea)
        if cv2.contourArea(best) < 0.5 * cv2.contourArea(contour):
            return contour
        return best + np.array([[x, y]], dtype=best.dtype)

    def _edge_support(self, contour, new_edges):
        """덩어리 테두리 픽셀 중 새로 생긴 윤곽선과 겹치는 비율 (반사·그림자는 테두리가 흐릿함)."""
        border = np.zeros(new_edges.shape, np.uint8)
        cv2.drawContours(border, [contour], -1, 255, 3)
        n = cv2.countNonZero(border)
        if n == 0:
            return 0.0
        return cv2.countNonZero(cv2.bitwise_and(border, new_edges)) / n

    def make_mask(self, frame):
        """화면 표시용 마스크 (흰색 = 막대 후보 영역)."""
        p = self.params
        if p.mode == "bg":
            r = self._bg_masks(frame)
            if r is None:
                return np.zeros(frame.shape[:2], np.uint8)
            masks, _ = r
            return cv2.bitwise_or(cv2.bitwise_or(masks[0], masks[1]), masks[2])
        self.note = ""
        hsv = cv2.cvtColor(self._blur(frame), cv2.COLOR_BGR2HSV)

        lo_s, hi_s = np.uint8(p.s_low), np.uint8(p.s_high)
        lo_v, hi_v = np.uint8(p.v_low), np.uint8(p.v_high)
        if p.h_low <= p.h_high:
            mask = cv2.inRange(
                hsv,
                np.array([p.h_low, lo_s, lo_v], np.uint8),
                np.array([p.h_high, hi_s, hi_v], np.uint8),
            )
        else:  # 빨강처럼 0/179를 넘나드는 색: H 하한 > H 상한이면 두 구간을 합친다
            m1 = cv2.inRange(
                hsv,
                np.array([p.h_low, lo_s, lo_v], np.uint8),
                np.array([179, hi_s, hi_v], np.uint8),
            )
            m2 = cv2.inRange(
                hsv, np.array([0, lo_s, lo_v], np.uint8), np.array([p.h_high, hi_s, hi_v], np.uint8)
            )
            mask = cv2.bitwise_or(m1, m2)

        if p.invert:
            mask = cv2.bitwise_not(mask)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)  # 점 잡음 제거
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)  # 막대 안 구멍 메우기
        return mask

    def _contours(self, frame):
        """→ (막대 후보 윤곽선 목록, 표시용 마스크)."""
        p = self.params
        if p.mode != "bg":
            mask = self.make_mask(frame)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            return list(contours), mask

        r = self._bg_masks(frame)
        if r is None:
            return [], np.zeros(frame.shape[:2], np.uint8)
        masks, new_edges, strengths = r
        # 밝아진 곳 / 어두워진 곳 / 색을 따로 찾는다
        #  → 흰 막대와 회색 막대가 붙어 있어도 한 덩어리로 합쳐지지 않는다
        cands = []
        thresholds = [float(p.bg_thresh), float(p.bg_thresh), float(p.color_thresh)]
        for m, strength, t in zip(masks, strengths, thresholds, strict=True):
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                if cv2.contourArea(c) < p.min_area:
                    continue
                if p.edge_ratio > 0 and self._edge_support(c, new_edges) < p.edge_ratio:
                    continue  # 테두리가 흐릿함 → 반사, 그림자, 조명 변화
                c = self._refine(c, strength, t)
                area = cv2.contourArea(c)
                if area >= p.min_area:
                    cands.append((area, c))
        # 같은 물체가 두 마스크에 걸린 경우(예: 색 있는 막대가 밝기도 바뀜) 큰 것 하나만
        cands.sort(key=lambda t: -t[0])
        kept = []
        for _area, c in cands:
            (cx, cy), (w, h), _ = cv2.minAreaRect(c)
            r_min = max(6.0, 0.5 * min(w, h))
            if all(np.hypot(cx - kx, cy - ky) > r_min for kx, ky, _ in kept):
                kept.append((cx, cy, c))
        mask = cv2.bitwise_or(cv2.bitwise_or(masks[0], masks[1]), masks[2])
        return [c for _, _, c in kept], mask

    def detect(self, frame, mapper=None):
        """프레임 → (막대 목록, 마스크). mapper가 있으면 로봇 좌표·길이·각도까지 계산."""
        contours, mask = self._contours(frame)

        found = []
        for c in contours:
            if cv2.contourArea(c) < self.params.min_area:
                continue
            rect = cv2.minAreaRect(c)
            (cx, cy), (w, h), _ = rect
            long_side, short_side = max(w, h), min(w, h)
            if short_side < 1 or long_side / short_side < self.params.min_aspect:
                continue

            box = cv2.boxPoints(rect)
            a, b = _long_axis_ends(box)
            # minAreaRect의 각도는 OpenCV 버전마다 규칙이 달라서 쓰지 않고 끝점으로 직접 계산
            ang_px = normalize_angle(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
            s = Stick(
                idx=0,
                box_px=box,
                center_px=(float(cx), float(cy)),
                end_a_px=(float(a[0]), float(a[1])),
                end_b_px=(float(b[0]), float(b[1])),
                length_px=float(long_side),
                width_px=float(short_side),
                angle_px=ang_px,
            )
            if mapper is not None:
                # 각도는 픽셀이 아니라 "로봇 좌표로 바꾼 끝점"으로 계산해야 정확하다
                A, B = mapper.to_robot([a, b])
                s.x = float((A[0] + B[0]) / 2)
                s.y = float((A[1] + B[1]) / 2)
                s.angle = normalize_angle(math.degrees(math.atan2(B[1] - A[1], B[0] - A[0])))
                s.length = float(np.hypot(B[0] - A[0], B[1] - A[1]))
                s.in_pick_zone = in_pick_zone(s.x, s.y)
            found.append(s)

        found.sort(key=lambda s: s.center_px[0])  # 화면 왼쪽부터 번호
        for i, s in enumerate(found, 1):
            s.idx = i
        return found, mask


# ============================================================
# 화면 표시
# ============================================================
COLOR_OK = (0, 200, 0)  # 집기 영역 안 막대
COLOR_OUT = (150, 150, 150)  # 집기 영역 밖 막대
COLOR_TARGET = (0, 140, 255)  # 선택된 막대
COLOR_ZONE = (255, 200, 0)  # 집기 영역 경계
COLOR_SLOT = (255, 0, 255)  # 놓기 칸


def _text(img, s, org, color, scale=0.55, bg=True):
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = int(org[0]), int(org[1])
    if bg:
        (w, h), base = cv2.getTextSize(s, font, scale, 1)
        cv2.rectangle(img, (x - 2, y - h - 4), (x + w + 2, y + base), (0, 0, 0), -1)
    cv2.putText(img, s, (x, y), font, scale, color, 1, cv2.LINE_AA)


def draw_detections(img, sticks, mapper=None, target=None, info_lines=(), targets=()):
    """img(BGR 또는 마스크) 위에 검출 결과를 그린 복사본을 돌려준다.

    target  : 수동 선택한 막대 1개 (TARGET 표시)
    targets : 음성/텍스트 명령의 실행 계획 [(막대, "1: -> P1"), ...] (여러 개 가능)
    """
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if mapper is not None:
        (x0, x1), (y0, y1) = config.PICK_X_RANGE, config.PICK_Y_RANGE
        zone = mapper.to_pixel([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).astype(np.int32)
        cv2.polylines(out, [zone], True, COLOR_ZONE, 2)
        top_left = zone[np.argmin(zone.sum(axis=1))]  # 화면에서 왼쪽 위 꼭짓점에 라벨
        _text(out, "PICK ZONE", top_left + np.array([4, 18]), COLOR_ZONE, 0.5)
        for n, (sx, sy) in config.PLACE_SLOTS.items():
            u, v = mapper.to_pixel([[sx, sy]])[0]
            cv2.circle(out, (int(u), int(v)), 18, COLOR_SLOT, 2)
            _text(out, f"P{n}", (u - 12, v - 24), COLOR_SLOT)

    for s in sticks:
        color = COLOR_OK if (s.in_pick_zone or not s.has_robot_coords) else COLOR_OUT
        cv2.polylines(out, [s.box_px.astype(np.int32)], True, color, 2)
        a = (int(s.end_a_px[0]), int(s.end_a_px[1]))
        b = (int(s.end_b_px[0]), int(s.end_b_px[1]))
        cv2.line(out, a, b, color, 1)
        c = (int(s.center_px[0]), int(s.center_px[1]))
        cv2.circle(out, c, 4, color, -1)
        if s.has_robot_coords:
            label = f"#{s.idx} {s.length:.0f}mm"
            sub = f"({s.x:.0f},{s.y:.0f}) {s.angle:+.0f}deg"
        else:
            label = f"#{s.idx} {s.length_px:.0f}px"
            sub = f"{s.angle_px:+.0f}deg"
        _text(out, label, (c[0] + 8, c[1] - 8), color)
        _text(out, sub, (c[0] + 8, c[1] + 14), color, 0.45)

    if target is not None:
        cv2.polylines(out, [target.box_px.astype(np.int32)], True, COLOR_TARGET, 4)
        tc = (int(target.center_px[0]), int(target.center_px[1]))
        _text(out, f"TARGET #{target.idx}", (tc[0] + 8, tc[1] - 30), COLOR_TARGET, 0.7)

    for st, label in targets:
        cv2.polylines(out, [st.box_px.astype(np.int32)], True, COLOR_TARGET, 4)
        tc = (int(st.center_px[0]), int(st.center_px[1]))
        _text(out, label, (tc[0] + 8, tc[1] - 30), COLOR_TARGET, 0.7)

    y = 24
    for line in info_lines:
        _text(out, line, (10, y), (255, 255, 255), 0.55)
        y += 24
    return out


# ============================================================
# 카메라 열기
# ============================================================
def open_camera(index=config.CAMERA_INDEX):
    """카메라를 열고 설정을 적용한다. (cap, 메시지 목록)을 돌려준다. 실패하면 cap=None.

    cap.set()이 True를 돌려줘도 실제로는 적용 안 되는 카메라가 많다.
    초점·노출이 고정됐는지는 화면을 보고 확인해야 한다.
    """
    msgs = []
    if sys.platform.startswith("win") and config.CAMERA_USE_DSHOW:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None, [f"카메라 {index} 열기 실패 (번호 확인, 다른 프로그램이 쓰고 있는지 확인)"]

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    if config.CAMERA_DISABLE_AUTOFOCUS:
        ok1 = cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        ok2 = cap.set(cv2.CAP_PROP_FOCUS, config.CAMERA_FOCUS)
        msgs.append(
            f"자동초점 끄기 요청 {'수락' if ok1 else '거부'}, "
            f"초점 고정 요청 {'수락' if ok2 else '거부'}"
        )
    if config.CAMERA_LOCK_EXPOSURE:
        # DirectShow: 0.25 = 수동 노출 (드라이버마다 무시될 수 있음)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        ok = cap.set(cv2.CAP_PROP_EXPOSURE, config.CAMERA_EXPOSURE)
        msgs.append(f"노출 고정 요청 {'수락' if ok else '거부'}")
    if config.CAMERA_LOCK_WHITE_BALANCE:
        ok = cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        msgs.append(f"자동 화이트밸런스 끄기 요청 {'수락' if ok else '거부'}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    msgs.append(f"카메라 {index} 열림: {w}x{h}")
    return cap, msgs


# ============================================================
# 단독 실행: 트랙바로 파라미터를 맞추며 검출 결과 확인
# ============================================================
_TRACKBARS = [  # (트랙바 이름, 파라미터 이름, 최대값)
    ("H low", "h_low", 179),
    ("H high", "h_high", 179),
    ("S low", "s_low", 255),
    ("S high", "s_high", 255),
    ("V low", "v_low", 255),
    ("V high", "v_high", 255),
    ("min area", "min_area", 20000),
    ("aspect x10", "min_aspect", 200),
    ("blur", "blur", 15),
    ("invert", "invert", 1),
    ("mode 1=bg 0=hsv", "mode", 1),
    ("bg diff", "bg_thresh", 120),
    ("color diff", "color_thresh", 120),
    ("edge % (x100)", "edge_ratio", 100),
]


def _trackbar_value(params, name):
    val = getattr(params, name)
    if name == "min_aspect":
        return int(round(val * 10))
    if name == "edge_ratio":
        return int(round(val * 100))
    if name == "mode":
        return 1 if val == "bg" else 0
    return int(val)


def _params_from_trackbars(win):
    vals = {name: cv2.getTrackbarPos(label, win) for label, name, _ in _TRACKBARS}
    vals["min_aspect"] = max(1.0, vals["min_aspect"] / 10.0)
    vals["invert"] = bool(vals["invert"])
    vals["mode"] = "bg" if vals["mode"] else "hsv"
    vals["edge_ratio"] = vals["edge_ratio"] / 100.0
    vals["bg_thresh"] = max(3, vals["bg_thresh"])
    vals["color_thresh"] = max(3, vals["color_thresh"])
    return VisionParams(**vals)


def _run_standalone(args):
    det = StickDetector()
    und = Undistorter()
    win, pwin = "stick detection", "params"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.namedWindow(pwin, cv2.WINDOW_NORMAL)
    for label, name, mx in _TRACKBARS:
        cv2.createTrackbar(label, pwin, _trackbar_value(det.params, name), mx, lambda _v: None)
    if args.bg:
        img = cv2.imread(args.bg)
        if img is None:
            print(f"빈 바닥 사진을 읽을 수 없음: {args.bg}")
            return
        det.set_background(und(img))
        print("[bg] 빈 바닥:", args.bg)
    elif det.background is not None:
        print("[bg] 빈 바닥:", config.BACKGROUND_FILE)

    cap, still = None, None
    if args.image:
        still = cv2.imread(args.image)
        if still is None:
            print(f"사진을 읽을 수 없음: {args.image}")
            return
    else:
        cap, msgs = open_camera(args.camera)
        for m in msgs:
            print("[camera]", m)
        if cap is None:
            return
    if und.enabled:
        print("[camera] 렌즈 왜곡 보정 적용")

    mapper, show_mask, fps, t_prev = None, False, 0.0, time.time()
    sticks = []
    bg_frames, bg_need = [], 0
    try:
        while True:
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    print("프레임 읽기 실패")
                    break
            else:
                frame = still.copy()
            frame = und(frame)
            if mapper is None:
                mapper = load_mapper(frame.shape[1], frame.shape[0])
                print("[map]", "없음" if mapper is None else mapper.source)
            if bg_need > 0:  # 빈 바닥: 여러 프레임 평균
                bg_frames.append(frame.copy())
                bg_need -= 1
                if bg_need == 0:
                    det.set_background(average_frames(bg_frames), config.BACKGROUND_FILE)
                    bg_frames = []
                    print("[bg] 빈 바닥 저장:", config.BACKGROUND_FILE)

            det.params = _params_from_trackbars(pwin)
            sticks, mask = det.detect(frame, mapper)

            now = time.time()
            dt = now - t_prev
            t_prev = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
            map_txt = (
                "none"
                if mapper is None
                else ("DUMMY (not real mm)" if mapper.is_dummy else "CALIBRATED")
            )
            info = [
                f"sticks: {len(sticks)}   fps: {fps:.1f}   mode: {det.params.mode}",
                f"map: {map_txt}",
                "q:quit  m:mask  s:save  p:params  d:print  b:empty table",
            ]
            if det.note:
                info.append(det.note)
            cv2.imshow(
                win, draw_detections(mask if show_mask else frame, sticks, mapper, info_lines=info)
            )

            key = cv2.waitKey(1 if cap is not None else 30) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("m"):
                show_mask = not show_mask
            elif key == ord("s"):
                config.CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
                path = config.CAPTURE_DIR / time.strftime("frame_%Y%m%d_%H%M%S.png")
                cv2.imwrite(str(path), frame)
                print("[save]", path)
            elif key == ord("b"):
                print("[bg] 빈 바닥 찍는 중... (막대 치움, 로봇 HOME, 손은 화면 밖)")
                bg_frames, bg_need = [], (15 if cap is not None else 1)
            elif key == ord("p"):
                det.params.save()
                print("[params] 저장:", config.VISION_PARAMS_FILE)
            elif key == ord("d"):
                print(f"--- 막대 {len(sticks)}개 ---")
                for s in sticks:
                    if s.has_robot_coords:
                        print(
                            f"#{s.idx}: x={s.x:.1f} y={s.y:.1f} angle={s.angle:+.1f} "
                            f"len={s.length:.1f}mm zone={s.in_pick_zone}"
                        )
                    else:
                        print(
                            f"#{s.idx}: center={s.center_px} len={s.length_px:.1f}px "
                            f"angle={s.angle_px:+.1f}"
                        )
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="막대 검출 단독 테스트")
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    ap.add_argument("--image", type=str, default=None)
    ap.add_argument("--bg", type=str, default=None, help="빈 바닥 사진 (배경 차이 모드 테스트)")
    _run_standalone(ap.parse_args())
