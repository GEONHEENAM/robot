"""
손가락으로 가리켜 막대 고르기 (7단계)

흐름 (말 없이 손만으로)
  1) 검지만 편 손(ONE)으로 막대 위를 POINT_DWELL_S(3초) 동안 가리킨다
       → 손이 막대를 가리므로 막대 위치는 "손이 들어오기 전" 스냅샷 기준으로 판정
  2) 선택되면 GUI가 TTS로 되묻는다
  3) 브이(TWO, 검지+중지)를 1초 유지 = 승인 / 손바닥(OPEN)을 1초 유지 = 취소
       (엄지척은 쓰지 않는다: 팀 손 판정 로직이 엄지를 판정에서 뺐기 때문)
  4) 승인 뒤에도 바로 출발하지 않는다. 손이 화면에서 POINT_CLEAR_S 동안 안 보여야
     출발 신호(clear)를 낸다. GUI는 그때 새 스냅샷으로 막대가 그대로인지 다시 확인한다.

이 파일은 mediapipe를 맨 위에서 import하지 않는다.
  - PointSelector, hit_test: 판정 로직만 있어서 카메라·모델 없이 pytest로 시험
  - HandTracker: 만들 때만 mediapipe를 import (모델: models/hand_landmarker.task)
손가락 모양 판정(ONE/TWO/OPEN...)은 팀 저장소 src/vision/gesture_logic.py를 그대로 쓴다.
  final/vision.py와 src/vision 패키지 이름이 겹쳐서 일반 import 대신 파일 경로로 불러온다.

단독 실행 (로봇 없이 선택 동작만 확인)
  python pointing.py [--camera N]
    → 카메라 화면에서 막대 검출 + 손 인식 + 선택 판정. 이벤트는 콘솔에 출력
    → s: 스냅샷 다시 찍기, q/ESC: 종료
"""

import importlib.util
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HAND_MODEL_FILE = REPO_ROOT / "models" / "hand_landmarker.task"
_GESTURE_LOGIC_FILE = REPO_ROOT / "src" / "vision" / "gesture_logic.py"


def _load_gesture_logic():
    name = "final_gesture_logic"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _GESTURE_LOGIC_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"손 판정 로직을 찾을 수 없음: {_GESTURE_LOGIC_FILE}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gesture_logic = _load_gesture_logic()
POINT = gesture_logic.ONE  # 검지만 폄 = 가리키기
CONFIRM_SIGN = gesture_logic.TWO  # 브이 = 승인
CANCEL_SIGN = gesture_logic.OPEN  # 손바닥 = 취소
INDEX_TIP = 8  # MediaPipe 랜드마크 번호: 검지 끝

# 상태
IDLE = "IDLE"  # 가리키기를 기다림
DWELL = "DWELL"  # 한 막대를 가리키는 중 (시간 재는 중)
CONFIRM = "CONFIRM"  # 선택됨, 브이/손바닥 기다림
WAIT = "WAIT"  # 승인됨, 손이 빠지길 기다림
LOCKED = "LOCKED"  # 끝난 직후: 가리키던 손을 내려야 다시 선택 가능


# ============================================================
# 손끝 → 막대
# ============================================================
def seg_dist(p, a, b):
    """점 p와 선분 ab 사이 거리 (픽셀)."""
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


@dataclass
class Hit:
    stick: object = None  # 가리킨 막대 (없으면 None)
    ambiguous: bool = False  # 두 막대 사이라 고를 수 없음
    dist: float = math.inf


def hit_test(tip, sticks, margin_px=20.0, ambig_px=12.0):
    """손끝 tip(u, v)이 어느 막대를 가리키는지.

    막대 긴 축(선분)까지의 거리 - 막대 반폭 이 margin_px 이하면 후보.
    후보가 둘 이상이고 거리 차이가 ambig_px 미만이면 애매 → 선택하지 않는다.
    """
    if tip is None or not sticks:
        return Hit()
    cands = []
    for s in sticks:
        d = seg_dist(tip, s.end_a_px, s.end_b_px) - float(s.width_px) / 2.0
        if d <= margin_px:
            cands.append((max(d, 0.0), s))
    if not cands:
        return Hit()
    cands.sort(key=lambda c: c[0])
    if len(cands) >= 2 and cands[1][0] - cands[0][0] < ambig_px:
        return Hit(None, True, cands[0][0])
    return Hit(cands[0][1], False, cands[0][0])


# ============================================================
# 선택 상태기계
# ============================================================
@dataclass
class PointSelector:
    """프레임마다 update()를 부르면 이벤트를 돌려준다. 시간은 호출하는 쪽이 넘긴다.

    이벤트 (튜플)
      ("selected", stick)   3초 가리키기 완료 → GUI가 계획을 만들고 되묻는다
      ("confirmed", None)   브이 1초 → GUI가 실행 시도 (손이 있으면 enter_wait)
      ("cancelled", None)   손바닥 1초 (CONFIRM·WAIT 상태에서)
      ("timeout", 단계)     CONFIRM / WAIT 이 너무 오래 걸림
      ("clear", None)       WAIT 상태에서 손이 clear_s 동안 안 보임 → 출발해도 됨
      ("ambiguous", None)   두 막대 사이를 1초 넘게 가리킴 (한 번만 알림)
    """

    dwell_s: float = 3.0
    grace_s: float = 0.5  # 손 인식이 잠깐 흔들려도 시간을 끊지 않는 여유
    hold_s: float = 1.0  # 브이·손바닥 유지 시간
    clear_s: float = 1.5  # 손이 이만큼 안 보여야 출발
    confirm_timeout_s: float = 15.0
    wait_timeout_s: float = 20.0
    release_s: float = 1.0  # LOCKED 해제: 가리키기 아닌 상태가 이만큼 이어져야
    margin_px: float = 20.0
    ambig_px: float = 12.0

    state: str = IDLE
    candidate: object = None
    since: float = 0.0  # 현재 상태(또는 후보) 시작 시각
    last_ok: float = 0.0  # DWELL: 마지막으로 같은 막대를 가리킨 시각
    hold_label: str | None = None
    hold_since: float = 0.0
    absent_since: float | None = None
    release_since: float | None = None
    ambig_since: float | None = None
    ambig_told: bool = False
    hit: Hit = field(default_factory=Hit)

    # ---------------- 외부에서 상태 바꾸기 ----------------
    def reset(self):
        self.state = IDLE
        self.candidate = None
        self.hold_label = None
        self.absent_since = None
        self.release_since = None
        self.ambig_since = None
        self.ambig_told = False

    def lock(self, now):
        """계획이 끝났거나 다른 경로로 취소됨 → 손을 내릴 때까지 새 선택 금지."""
        self.reset()
        self.state = LOCKED
        self.since = now

    def reopen(self, now):
        """승인했지만 실행 조건이 안 맞음(로봇 미연결 등) → 다시 승인/취소를 기다린다."""
        self.state = CONFIRM
        self.since = now
        self.hold_label = None
        self.absent_since = None

    def enter_wait(self, now):
        """GUI가 실행 직전에 부른다: 손이 빠지면 clear 이벤트."""
        self.state = WAIT
        self.since = now
        self.hold_label = None
        self.absent_since = None

    # ---------------- 진행률 (화면 표시용) ----------------
    def progress(self, now):
        if self.state == DWELL:
            return min(1.0, (now - self.since) / self.dwell_s) if self.dwell_s > 0 else 1.0
        if self.state == WAIT and self.absent_since is not None:
            return min(1.0, (now - self.absent_since) / self.clear_s) if self.clear_s > 0 else 1.0
        return 0.0

    def hold_progress(self, now):
        if self.hold_label is None or self.hold_s <= 0:
            return 0.0
        return min(1.0, (now - self.hold_since) / self.hold_s)

    def _held(self, label, want, now):
        """label이 want로 hold_s 동안 이어졌으면 True."""
        if label != want:
            if self.hold_label == want:
                self.hold_label = None
            return False
        if self.hold_label != want:
            self.hold_label = want
            self.hold_since = now
            return False
        return now - self.hold_since >= self.hold_s

    # ---------------- 프레임마다 ----------------
    def update(self, label, tip, sticks, now, allowed=True):
        """label: gesture_logic 판정(None=손 없음), tip: 검지 끝 픽셀 또는 None,
        sticks: 손이 들어오기 전 스냅샷의 막대 목록, allowed: GUI가 새 선택을 받을 수 있는지
        """
        st = self.state
        pointing = label == POINT and tip is not None
        self.hit = hit_test(tip, sticks, self.margin_px, self.ambig_px) if pointing else Hit()

        if st == IDLE:
            if not allowed or not pointing:
                self.ambig_since = None
                self.ambig_told = False
                return None
            if self.hit.ambiguous:
                if self.ambig_since is None:
                    self.ambig_since = now
                if not self.ambig_told and now - self.ambig_since >= 1.0:
                    self.ambig_told = True
                    return ("ambiguous", None)
                return None
            self.ambig_since = None
            if self.hit.stick is not None:
                self.state = DWELL
                self.candidate = self.hit.stick
                self.since = self.last_ok = now
            return None

        if st == DWELL:
            if not allowed:
                self.reset()
                return None
            if pointing and self.hit.stick is self.candidate:
                self.last_ok = now
                if now - self.since >= self.dwell_s:
                    self.state = CONFIRM
                    self.since = now
                    self.hold_label = None
                    return ("selected", self.candidate)
            elif pointing and self.hit.stick is not None:
                self.candidate = self.hit.stick  # 다른 막대로 옮김 → 처음부터
                self.since = self.last_ok = now
            elif now - self.last_ok > self.grace_s:
                self.reset()
            return None

        if st == CONFIRM:
            if self._held(label, CONFIRM_SIGN, now):
                self.state = WAIT
                self.since = now
                self.hold_label = None
                self.absent_since = None
                return ("confirmed", None)
            if self._held(label, CANCEL_SIGN, now):
                self.lock(now)
                return ("cancelled", None)
            if now - self.since > self.confirm_timeout_s:
                self.lock(now)
                return ("timeout", CONFIRM)
            return None

        if st == WAIT:
            if self._held(label, CANCEL_SIGN, now):
                self.lock(now)
                return ("cancelled", None)
            if label is not None:
                self.absent_since = None
            else:
                if self.absent_since is None:
                    self.absent_since = now
                if now - self.absent_since >= self.clear_s:
                    self.lock(now)
                    return ("clear", None)
            if now - self.since > self.wait_timeout_s:
                self.lock(now)
                return ("timeout", WAIT)
            return None

        # LOCKED
        if label == POINT:
            self.release_since = None
        else:
            if self.release_since is None:
                self.release_since = now
            if now - self.release_since >= self.release_s:
                self.reset()
        return None


# ============================================================
# MediaPipe 손 인식 (src/vision/gesture.py와 같은 Tasks API)
# ============================================================
@dataclass
class HandFrame:
    label: str | None  # gesture_logic 판정 (None = 손 없음)
    tip: tuple | None  # 손이 1개일 때 검지 끝 픽셀 (u, v)
    hands: list = field(default_factory=list)  # 손마다 픽셀 좌표 21개


class HandTracker:
    """카메라 프레임(BGR) → HandFrame. 만든 스레드에서만 사용한다."""

    def __init__(self, model_path=HAND_MODEL_FILE, max_hands=2):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"손 모델 파일이 없음: {model_path}\n"
                "저장소 맨 위 폴더에서 python tools/download_hand_model.py 실행"
            )
        try:
            import mediapipe as mp
        except ImportError as e:
            raise RuntimeError("mediapipe 미설치: pip install -r requirements.txt") from e
        import cv2

        self._cv2 = cv2
        self._mp = mp
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,  # 2개까지 찾아야 '손 여러 개 → 선택 안 함'을 판단
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self.connections = [
            (c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS
        ]
        self._last_ts = -1

    def detect(self, bgr, ts_s):
        """ts_s: 프레임 시각(초). VIDEO 모드는 시각이 반드시 늘어나야 한다."""
        h, w = bgr.shape[:2]
        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int(ts_s * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)

        hands, scores = [], []
        for i, lms in enumerate(result.hand_landmarks):
            hands.append([(int(p.x * w), int(p.y * h)) for p in lms])
            cats = result.handedness[i] if i < len(result.handedness) else []
            scores.append(cats[0].score if cats else 0.0)
        label = gesture_logic.classify_frame(list(zip(hands, scores, strict=True)))
        tip = hands[0][INDEX_TIP] if len(hands) == 1 else None
        return HandFrame(label, tip, hands)

    def close(self):
        self._landmarker.close()


# ============================================================
# 화면 표시 (OpenCV 글자는 영어만 됨)
# ============================================================
def draw_pointing(img, hf, sel, now, connections=()):
    """img 위에 손 뼈대, 손끝, 진행 원, 상태 문구를 그린다 (img를 직접 바꿈)."""
    import cv2

    yellow, cyan, green = (0, 220, 255), (255, 200, 0), (0, 200, 0)
    red, white = (60, 60, 230), (255, 255, 255)
    if hf is not None:
        for pts in hf.hands:
            for a, b in connections:
                cv2.line(img, pts[a], pts[b], (0, 255, 0), 1, cv2.LINE_AA)
            for p in pts:
                cv2.circle(img, p, 2, white, -1, cv2.LINE_AA)

    cand = sel.candidate if sel.state in (DWELL, CONFIRM) else None
    if cand is not None:
        box = cand.box_px.astype("int32")
        cv2.polylines(img, [box], True, yellow if sel.state == DWELL else cyan, 4)

    tip = hf.tip if hf is not None else None
    if tip is not None:
        cv2.circle(img, tip, 8, yellow, 2, cv2.LINE_AA)
        if sel.state == DWELL:
            ang = int(360 * sel.progress(now))
            cv2.ellipse(img, tip, (22, 22), -90, 0, ang, yellow, 4, cv2.LINE_AA)
        elif sel.hit.ambiguous and sel.state == IDLE:
            cv2.circle(img, tip, 22, red, 2, cv2.LINE_AA)

    if sel.state == DWELL:
        sec = sel.progress(now) * sel.dwell_s
        text, color = f"POINT #{cand.idx}: {sec:.1f}/{sel.dwell_s:.0f}s", yellow
    elif sel.state == CONFIRM:
        hp = sel.hold_progress(now)
        text = f"#{cand.idx} SELECTED  V = RUN  /  PALM = CANCEL"
        if sel.hold_label is not None:
            text += f"  ({sel.hold_label} {hp * 100:.0f}%)"
        color = cyan
    elif sel.state == WAIT:
        if sel.absent_since is None:
            text, color = "REMOVE HAND FROM VIEW", red
        else:
            sec = sel.progress(now) * sel.clear_s
            text, color = f"HAND CLEAR {sec:.1f}/{sel.clear_s:.1f}s", green
    elif sel.state == LOCKED:
        text, color = "LOWER HAND", white
    elif sel.hit.ambiguous:
        text, color = "BETWEEN STICKS - POINT AT ONE", red
    else:
        text, color = "POINT AT A STICK", white
    h = img.shape[0]
    cv2.putText(img, text, (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)


# ============================================================
# 단독 실행: 로봇 없이 가리키기 판정만 확인
# ============================================================
def main(argv=None):
    import argparse
    import time

    import config
    import cv2

    from vision import StickDetector, Undistorter, draw_detections, load_mapper, open_camera

    ap = argparse.ArgumentParser(description="손가락 가리키기 선택 확인 (로봇 없음)")
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    args = ap.parse_args(argv)

    cap, msgs = open_camera(args.camera)
    for m in msgs:
        print(m)
    if cap is None:
        print("카메라를 열 수 없음")
        return 1
    tracker = HandTracker(config.HAND_MODEL_FILE)
    detector, undistort, mapper = StickDetector(), Undistorter(), None
    sel = PointSelector(
        dwell_s=config.POINT_DWELL_S,
        clear_s=config.POINT_CLEAR_S,
        margin_px=config.POINT_MARGIN_PX,
        ambig_px=config.POINT_AMBIG_PX,
    )
    snap, last_hand, snap_ts = [], 0.0, 0.0
    print("손을 치운 상태에서 시작하세요. 손이 1.5초 안 보이면 스냅샷을 자동으로 찍습니다.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            now = time.time()
            frame = undistort(frame)
            if mapper is None:
                mapper = load_mapper(frame.shape[1], frame.shape[0])
            sticks, _ = detector.detect(frame, mapper)
            hf = tracker.detect(frame, now)
            if hf.label is not None:
                last_hand = now
            elif (
                sel.state in (IDLE, LOCKED)
                and now - last_hand > sel.clear_s
                and (snap_ts < last_hand or not snap)
            ):
                snap, snap_ts = list(sticks), now
                print(f"스냅샷: 막대 {len(snap)}개")
            ev = sel.update(hf.label, hf.tip, snap, now, allowed=bool(snap) and snap_ts > 0)
            if ev:
                kind, val = ev
                print(f"[{kind}]" + (f" 막대 #{val.idx}" if kind == "selected" else ""))
                if kind == "confirmed":
                    sel.enter_wait(now)
                elif kind == "clear":
                    print("→ 실제 GUI라면 여기서 새 스냅샷 확인 후 PICK을 보냄")
            img = draw_detections(frame, snap, mapper, info_lines=[f"snapshot: {len(snap)}"])
            draw_pointing(img, hf, sel, now, tracker.connections)
            cv2.imshow("pointing test", img)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                snap, snap_ts = list(sticks), now
                print(f"스냅샷(수동): 막대 {len(snap)}개")
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
