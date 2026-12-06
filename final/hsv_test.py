"""카메라 화면에서 마우스로 선택한 영역의 OpenCV HSV 값을 확인한다."""

import argparse

import cv2
import numpy as np

import config
from vision import mean_hue, open_camera

WINDOW = "hsv_test"


class Selection:
    def __init__(self):
        self.start = None
        self.end = None
        self.dragging = False

    def on_mouse(self, event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start = self.end = (x, y)
            self.dragging = True
        elif self.dragging and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            self.end = (x, y)
            self.dragging = event != cv2.EVENT_LBUTTONUP
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.start = self.end = None
            self.dragging = False

    def bounds(self, width, height):
        if self.start is None or self.end is None:
            return None
        x0, x1 = sorted(max(0, min(x, width - 1)) for x in (self.start[0], self.end[0]))
        y0, y1 = sorted(max(0, min(y, height - 1)) for y in (self.start[1], self.end[1]))
        if x0 == x1 or y0 == y1:
            return None
        return x0, y0, x1, y1


def hsv_lines(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    s, v = hsv[:, 1], hsv[:, 2]
    sv_lo, sv_hi = np.percentile(hsv[:, 1:], (5, 95), axis=0)

    # H는 179 다음에 0으로 돌아가므로 선형 평균을 쓰면 빨강에서 틀어진다.
    # 채도가 0인 픽셀에는 색상이 없으므로 H 통계에서 제외한다.
    hue = hsv[s > 0, 0].astype(float)
    center = mean_hue(hsv)
    h_average, h_range = "n/a", "n/a"
    if center is not None:
        offsets = (hue - center + 90) % 180 - 90
        lo, hi = np.percentile(offsets, (5, 95))
        h_average = f"{round(center, 1) % 180:.1f}"
        h_range = f"{round(center + lo) % 180}-{round(center + hi) % 180}"

    return (
        f"Mean   H: {h_average}  S: {s.mean():.1f}  V: {v.mean():.1f}",
        f"P05-95 H: {h_range}  S: {sv_lo[0]:.0f}-{sv_hi[0]:.0f}"
        f"  V: {sv_lo[1]:.0f}-{sv_hi[1]:.0f}",
    )


def main():
    parser = argparse.ArgumentParser(description="카메라에서 선택한 사각형의 HSV 측정")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="카메라 번호")
    args = parser.parse_args()

    cap, messages = open_camera(args.camera)
    for message in messages:
        print(message)
    if cap is None:
        return 1

    selection = Selection()
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, selection.on_mouse)
        while True:
            ok, frame = cap.read()
            if not ok:
                print("카메라 프레임을 읽을 수 없습니다.")
                return 1

            display = frame.copy()
            height, width = frame.shape[:2]
            lines = ["Drag: measure HSV   Right click: clear   Q/Esc: quit"]
            bounds = selection.bounds(width, height)
            if bounds is not None:
                x0, y0, x1, y1 = bounds
                roi = frame[y0 : y1 + 1, x0 : x1 + 1]
                lines.extend(hsv_lines(roi))
                cv2.rectangle(display, (x0, y0), (x1, y1), (0, 255, 0), 2)

            for index, line in enumerate(lines):
                origin = (8, 22 + 22 * index)
                cv2.putText(display, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
                cv2.putText(display, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,) * 3, 1)

            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return 0
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
