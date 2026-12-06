"""1920×1080 ChArUco 렌즈 보정 테스트 및 카메라 파라미터 저장."""

import argparse
import tempfile
import time
from pathlib import Path

import config
import cv2
import numpy as np

from vision import open_camera

WINDOW = "ChArUco distortion test"
MIN_CORNERS = 6
FRAME_TIMEOUT_S = 3.0


def make_board(cols, rows, square_mm, marker_mm):
    if cols < 3 or rows < 3 or cols * rows // 2 > 50:
        raise ValueError("보드는 최소 3×3칸이어야 하고 마커는 최대 50개입니다.")
    if not 0 < marker_mm < square_mm or not np.isfinite(square_mm):
        raise ValueError("마커 한 변이 체커보드 한 칸보다 작아야 합니다.")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard((cols, rows), square_mm, marker_mm, dictionary)


def write_board(board, path):
    cols, rows = board.getChessboardSize()
    square_mm = board.getSquareLength()
    # 흰 바깥 여백을 포함하고 한 칸마다 동일한 픽셀 수로 렌더링한다.
    square_px = max(120, round(square_mm * 10))
    margin = square_px // 3
    width, height = cols * square_px + 2 * margin, rows * square_px + 2 * margin
    board_image = board.generateImage((width, height), margin, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", board_image)
    if not ok:
        raise OSError("보드 이미지 인코딩 실패")
    with path.open("xb") as output:
        output.write(encoded.tobytes())
    print(f"보드 저장: {path}")
    print(f"인쇄 후 체커보드 한 칸이 {square_mm:g} mm인지 자로 확인하세요.")


def match_view(board, corners, ids):
    if ids is None or len(ids) < MIN_CORNERS or board.checkCharucoCornersCollinear(ids):
        return None
    return board.matchImagePoints(corners, ids)


def normalize_detection(corners, ids, corner_count):
    """OpenCV 바인딩의 배열 모양과 관계없이 (N,1,2), (N,1)로 맞춘다."""
    points = np.asarray(corners if corners is not None else [], dtype=np.float32)
    labels = np.asarray(ids if ids is not None else [], dtype=np.int32).reshape(-1, 1)
    if (
        points.size != 2 * labels.size
        or not np.isfinite(points).all()
        or np.any((labels < 0) | (labels >= corner_count))
        or np.unique(labels).size != labels.size
    ):
        return None, None
    return np.ascontiguousarray(points.reshape(-1, 1, 2)), np.ascontiguousarray(labels)


def detect_view(frame, marker_detector, board_detector, board_ids, corner_count):
    marker_corners, marker_ids, _ = marker_detector.detectMarkers(frame)
    labels = [] if marker_ids is None else marker_ids.ravel().tolist()
    known = [label for label in labels if label in board_ids]
    corners, ids = normalize_detection(None, None, corner_count)
    if not labels:
        hint = "No ArUco markers. Bring one board closer and keep it still."
    elif not known:
        hint = "ArUco found, but no IDs belong to this board."
    elif len(known) != len(set(known)):
        hint = "Repeated board IDs. Keep only one board in view."
    else:
        corners, ids, _, _ = board_detector.detectBoard(
            frame, markerCorners=marker_corners, markerIds=marker_ids
        )
        corners, ids = normalize_detection(corners, ids, corner_count)
        if ids is None:
            hint = "Unpaired ChArUco corner data skipped."
        elif len(ids) < MIN_CORNERS:
            hint = "ArUco found; too few ChArUco corners. Check board layout and visibility."
        else:
            hint = None
    return corners, ids, marker_corners, labels, len(known), hint


def fit_camera(views, image_size):
    objects, pixels = zip(*views, strict=True)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        list(objects), list(pixels), image_size, None, None
    )
    if not (np.isfinite(rms) and np.isfinite(K).all() and np.isfinite(dist).all()):
        raise ValueError("유효한 보정값을 얻지 못했습니다. 다른 위치와 각도의 샘플을 찍으세요.")
    per_view = []
    for obj, px, rvec, tvec in zip(objects, pixels, rvecs, tvecs, strict=True):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        delta = projected.reshape(-1, 2) - px.reshape(-1, 2)
        per_view.append(float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))))
    return rms, K, dist, np.array(per_view)


def save_calibration(path, result, image_size, camera_index, board):
    rms, K, dist, per_view = result
    path.parent.mkdir(parents=True, exist_ok=True)
    output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            np.savez(
                output,
                K=K,
                dist=dist,
                image_size=image_size,
                camera_index=camera_index,
                rms_px=rms,
                per_view_rms_px=per_view,
                dictionary="DICT_4X4_50",
                squares=board.getChessboardSize(),
                square_mm=board.getSquareLength(),
                marker_mm=board.getMarkerLength(),
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def put_label(img, label, row):
    p = (10, 25 + 24 * row)
    cv2.putText(img, label, p, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, label, p, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def camera_test(args, board):
    cap, messages = open_camera(args.camera)
    for message in messages:
        print(message)
    if cap is None:
        return 1

    views = []
    image_size = None
    result, maps = None, None
    status = "Move and tilt the board. Include the edges of the image."
    waiting = np.zeros((240, 640, 3), dtype=np.uint8)
    put_label(waiting, "Waiting for camera frames... Q/Esc: quit", 0)
    missing_since = None
    window_was_visible = False

    def preview_key(delay):
        nonlocal window_was_visible
        key = cv2.waitKey(delay) & 0xFF
        try:
            visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) > 0
        except cv2.error:
            visible = False
        closed = window_was_visible and not visible
        window_was_visible |= visible
        return key, closed

    try:
        detector = cv2.aruco.CharucoDetector(board)
        marker_detector = cv2.aruco.ArucoDetector(board.getDictionary())
        board_ids = set(board.getIds().ravel().tolist())
        corner_count = len(board.getChessboardCorners())
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 580)
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                now = time.monotonic()
                if missing_since is None:
                    missing_since = now
                if now - missing_since >= FRAME_TIMEOUT_S:
                    stage = (
                        "첫 프레임을 받지 못했습니다"
                        if image_size is None
                        else "영상 수신이 끊겼습니다"
                    )
                    raise OSError(
                        f"카메라 {args.camera}: {stage}. "
                        "카메라 번호와 다른 앱의 사용 여부를 확인하세요."
                    )
                cv2.imshow(WINDOW, waiting)
                key, closed = preview_key(30)
                if key in (27, ord("q")) or closed:
                    return 0
                continue
            missing_since = None
            size = (frame.shape[1], frame.shape[0])
            if image_size is None:
                print(f"카메라 {args.camera} 첫 프레임: {size[0]}x{size[1]}", flush=True)
            if size != (config.CAMERA_WIDTH, config.CAMERA_HEIGHT):
                raise OSError(
                    f"현재 {size[0]}×{size[1]} / 보정에 필요한 해상도 "
                    f"{config.CAMERA_WIDTH}×{config.CAMERA_HEIGHT}. 카메라 설정을 확인하세요."
                )
            image_size = size

            corners, ids, markers, labels, known, detection_hint = detect_view(
                frame, marker_detector, detector, board_ids, corner_count
            )
            if maps is None:
                display = frame.copy()
                for marker in markers:
                    outline = np.rint(marker).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(display, [outline], True, (0, 180, 255), 1)
                if corners is not None:
                    for x, y in corners.reshape(-1, 2):
                        cv2.circle(display, (round(float(x)), round(float(y))), 4, (0, 220, 0), 2)
            else:
                corrected = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
                resized = (max(1, image_size[0] // 2), max(1, image_size[1] // 2))
                left = cv2.resize(frame, resized, interpolation=cv2.INTER_AREA)
                right = cv2.resize(corrected, resized, interpolation=cv2.INTER_AREA)
                put_label(left, "Original", 0)
                put_label(right, "Undistorted", 0)
                display = np.hstack((left, right))
            count = 0 if ids is None else len(ids)
            put_label(display, "SPACE capture | U undo | C calibrate | S save | Q quit", 1)
            put_label(
                display,
                f"ArUco: {len(labels)} ({known} board IDs) | Corners: {count}"
                f" | Samples: {len(views)}/{args.min_views}",
                2,
            )
            put_label(display, status, 3)
            if detection_hint is not None and maps is None:
                put_label(display, detection_hint, 4)
            cv2.imshow(WINDOW, display)
            key, closed = preview_key(1)
            if key in (27, ord("q")) or closed:
                return 0
            if key == ord(" "):
                view = match_view(board, corners, ids)
                if view is None:
                    status = "Need at least 6 non-collinear ChArUco corners."
                    continue
                views.append(view)
                result, maps = None, None
                status = f"Captured sample {len(views)}. Change position and tilt."
            elif key == ord("u") and views:
                views.pop()
                result, maps = None, None
                status = "Removed the last sample."
            elif key == ord("c"):
                if len(views) < args.min_views:
                    status = f"Capture at least {args.min_views} views first."
                    continue
                try:
                    fitted = fit_camera(views, image_size)
                    rms, K, dist, per_view = fitted
                    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, image_size, 0)
                    maps = cv2.initUndistortRectifyMap(
                        K, dist, None, new_K, image_size, cv2.CV_16SC2
                    )
                except (cv2.error, ValueError) as exc:
                    status = "Calibration failed. See terminal."
                    print(exc)
                    continue
                result = fitted
                status = f"Fit RMS: {rms:.3f} px   Worst view: {per_view.max():.3f} px"
                print(status)
                print(f"초점거리 추정 fx={K[0, 0]:.1f} px, fy={K[1, 1]:.1f} px")
                print("Per-view RMS (px):", np.round(per_view, 3).tolist())
            elif key == ord("s") and result is not None:
                try:
                    save_calibration(args.output, result, image_size, args.camera, board)
                except OSError as exc:
                    status = "Save failed. See terminal."
                    print(exc)
                else:
                    status = "Saved camera calibration."
                    print(f"카메라 보정 저장: {args.output}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="카메라 번호")
    parser.add_argument("--cols", type=int, default=7, help="체커보드 가로 칸 수")
    parser.add_argument("--rows", type=int, default=5, help="체커보드 세로 칸 수")
    parser.add_argument("--square-mm", type=float, default=25, help="체커보드 한 칸의 길이(mm)")
    parser.add_argument(
        "--marker-mm", type=float, default=18, help="검은 테두리를 포함한 마커 한 변의 길이(mm)"
    )
    parser.add_argument("--board-image", type=Path, help="지정한 PNG를 만들고 종료")
    parser.add_argument("--min-views", type=int, default=10, help="보정에 필요한 최소 샘플 수")
    parser.add_argument(
        "--output", type=Path, default=config.CHARUCO_CALIB_FILE, help="보정 NPZ 저장 경로"
    )
    args = parser.parse_args()

    try:
        board = make_board(args.cols, args.rows, args.square_mm, args.marker_mm)
        if args.board_image is not None:
            if args.board_image.suffix.lower() != ".png":
                parser.error("--board-image 경로는 .png여야 합니다.")
            write_board(board, args.board_image)
            return 0
        if args.min_views < 3 or args.output.suffix.lower() != ".npz":
            parser.error("--min-views는 3 이상이고 --output은 .npz 경로여야 합니다.")
        if args.output.resolve() == config.CAMERA_CALIB_FILE.resolve():
            parser.error("프로젝트가 사용하는 camera.npz는 테스트 중 덮어쓸 수 없습니다.")
        print(
            f"보드: DICT_4X4_50, {args.cols}×{args.rows}칸, "
            f"한 칸 {args.square_mm:g} mm, 마커 {args.marker_mm:g} mm"
        )
        return camera_test(args, board)
    except (AttributeError, OSError, ValueError, cv2.error) as exc:
        print(f"[ChArUco] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
