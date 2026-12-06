"""로봇 연결 없이 카메라 픽셀과 이미 측정한 로봇 XY를 대응시킨다."""

import cv2
import numpy as np
from calibrate import (
    compute_homography,
    compute_homography_residuals,
    grid_points,
    refine_click,
    save_result,
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from ui_layout import fit_to_screen, scrollable

from vision import PixelToRobot

# 수동 입력과 ArUco가 로봇이 찍는 3×3 좌표를 공유한다.
CALIBRATION_POINTS = tuple(grid_points())
ARUCO_REQUIRED = {1: 0, 2: 2, 3: 6, 4: 8, 0: 4}
ARUCO_EDGES = {5: 1, 6: 3, 7: 5, 8: 7}
ARUCO_ROWS = ARUCO_REQUIRED | ARUCO_EDGES


def detect_aruco_points(gray):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(gray)
    labels = [] if ids is None else ids.ravel().tolist()
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    pixels = {}
    for marker_id, marker in zip(labels, corners, strict=True):
        if marker_id not in ARUCO_ROWS:
            continue
        row = ARUCO_ROWS[marker_id]
        if row in pixels:
            raise ValueError(f"ArUco ID {marker_id}가 중복됩니다. 마커를 하나씩만 배치하세요.")
        quad = np.asarray(marker, dtype=np.float32).reshape(4, 2)
        if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
            raise ValueError(f"ArUco ID {marker_id}의 네 모서리를 확인하세요.")
        # 원근 때문에 네 꼭짓점의 단순 평균과 실제 인쇄 마커의 중심은 다를 수 있다.
        marker_map = cv2.getPerspectiveTransform(square, quad)
        u, v = cv2.perspectiveTransform(np.array([[[0.5, 0.5]]]), marker_map)[0, 0]
        pixels[row] = (float(u), float(v))
    missing = [str(i) for i, row in ARUCO_REQUIRED.items() if row not in pixels]
    if missing:
        raise ValueError(f"ArUco 마커가 보이지 않습니다. 누락 ID {', '.join(missing)}")
    return pixels


def check_aruco_layout(pixels):
    outline = np.float32(pixels)[[0, 1, 3, 2]]
    if not cv2.isContourConvex(outline) or cv2.pointPolygonTest(outline, pixels[4], False) <= 0:
        raise ValueError("모서리 ID 1~4의 배치와 중앙 ID 0의 위치를 확인하세요.")


class CalibrationImage(QLabel):
    clicked = pyqtSignal(float, float, bool)

    def __init__(self, frame):
        super().__init__()
        self.setMinimumSize(160, 100)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background: #111;")
        self.show_frame(frame)

    def show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.frame_height, self.frame_width = rgb.shape[:2]
        image = QImage(
            rgb.data,
            self.frame_width,
            self.frame_height,
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        )
        self.source_pixmap = QPixmap.fromImage(image)
        self.update_pixmap()

    def update_pixmap(self):
        pixmap = self.source_pixmap.scaled(
            self.contentsRect().size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_pixmap()

    def mousePressEvent(self, event):
        image_area = self.pixmap().rect()
        image_area.moveCenter(self.contentsRect().center())
        pos = event.position().toPoint()
        if event.button() == Qt.MouseButton.LeftButton and image_area.contains(pos):
            u = (pos.x() - image_area.left()) * self.frame_width / image_area.width()
            v = (pos.y() - image_area.top()) * self.frame_height / image_area.height()
            manual = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self.clicked.emit(u, v, manual)


class BlockMeasurementDialog(QDialog):
    TITLE = "블록 평면 측정"

    def __init__(self, frame, mapper, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.TITLE)
        self.frame = frame
        self.mapper = mapper
        self.corners = []
        self.zoom_origin = None
        self.selecting_zoom = False

        layout = QVBoxLayout(self)
        hint = QLabel("작업대와 같은 평면에 있는 네 꼭짓점을 둘레 순서대로 클릭하세요.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.image = CalibrationImage(frame)
        self.image.clicked.connect(self.add_corner)
        layout.addWidget(self.image, 1)
        controls = QHBoxLayout()
        self.zoom_button = QPushButton("확대")
        self.zoom_button.clicked.connect(self.toggle_zoom)
        controls.addWidget(self.zoom_button)
        undo = QPushButton("한 점 취소")
        undo.clicked.connect(self.undo_corner)
        controls.addWidget(undo)
        reset = QPushButton("처음부터")
        reset.clicked.connect(self.reset_corners)
        controls.addWidget(reset)
        controls.addStretch()
        close = QPushButton("닫기")
        close.clicked.connect(self.reject)
        controls.addWidget(close)
        layout.addLayout(controls)
        self.result = QLabel()
        self.result.setWordWrap(True)
        layout.addWidget(self.result)
        self.update_measurement()
        fit_to_screen(self, 1200, 820)

    def add_corner(self, u, v, _manual):
        if self.selecting_zoom:
            height, width = self.frame.shape[:2]
            left = max(0, min(round(u) - 240, width - 480))
            top = max(0, min(round(v) - 135, height - 270))
            self.zoom_origin = (left, top)
            self.selecting_zoom = False
            self.zoom_button.setText("전체 보기")
            self.update_measurement()
            return
        if len(self.corners) < 4:
            if self.zoom_origin is not None:
                left, top = self.zoom_origin
                u, v = u + left, v + top
            self.corners.append((u, v))
            self.update_measurement()

    def toggle_zoom(self):
        if self.zoom_origin is not None or self.selecting_zoom:
            self.zoom_origin = None
            self.selecting_zoom = False
            self.zoom_button.setText("확대")
        else:
            self.selecting_zoom = True
            self.zoom_button.setText("확대 취소")
        self.update_measurement()

    def undo_corner(self):
        if self.corners:
            self.corners.pop()
            self.update_measurement()

    def reset_corners(self):
        self.corners.clear()
        self.update_measurement()

    def update_measurement(self):
        display = self.frame.copy()
        corners = np.rint(self.corners).astype(np.int32)
        if len(corners) >= 2:
            cv2.polylines(display, [corners], len(corners) == 4, (0, 210, 255), 2, cv2.LINE_AA)
        for index, (u, v) in enumerate(corners, 1):
            cv2.circle(display, (u, v), 4, (0, 210, 255), -1, cv2.LINE_AA)
            cv2.putText(
                display,
                str(index),
                (u + 7, v - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 210, 255),
                2,
                cv2.LINE_AA,
            )
        if self.zoom_origin is not None:
            left, top = self.zoom_origin
            display = display[top : top + 270, left : left + 480]
        self.image.show_frame(display)
        if self.selecting_zoom:
            self.result.setText("확대할 블록을 클릭하세요.")
            return
        if len(corners) < 4:
            self.result.setText(f"꼭짓점 {len(corners)}/4")
            return
        outline = np.asarray(self.corners, dtype=np.float32)
        if not cv2.isContourConvex(outline) or cv2.contourArea(outline) < 4:
            self.result.setText("네 꼭짓점을 둘레 순서대로 클릭하세요.")
            return
        xy = self.mapper.to_robot(self.corners)
        edges = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
        width, length = sorted((edges[:2] + edges[2:]) / 2)
        x, y = xy.mean(axis=0)
        x_span, y_span = np.ptp(xy, axis=0)
        self.result.setText(
            f"평면 길이 {length:.1f} mm / 폭 {width:.1f} mm\n"
            f"축별 범위 X {x_span:.1f} / Y {y_span:.1f} mm\n"
            f"중심 X {x:.1f} / Y {y:.1f} mm"
        )


class CalibrationDialog(QDialog):
    def __init__(self, frame, camera_index, mapper, parent=None):
        super().__init__(parent)
        self.setWindowTitle("카메라 좌표 캘리브레이션")
        self.frame = frame.copy()
        self.gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        self.camera_index = camera_index
        self.previous_mapper = mapper if mapper is not None and not mapper.is_dummy else None
        self.pixels = {}
        self.result = None
        self.aruco_mode = False

        layout = QVBoxLayout(self)
        body = QWidget()
        form = QVBoxLayout(body)
        layout.addWidget(scrollable(body), 1)
        for text in (
            "고정 XY 좌표에 놓인 마커를 화면에서 1번부터 9번까지 클릭하세요.",
            "ArUco ID 1→1번, 2→3번, 3→7번, 4→9번, 0→5번(중앙)",
            "가장자리 검증용 ArUco ID 5→2번, 6→4번, 7→6번, 8→8번",
        ):
            note = QLabel(text)
            note.setWordWrap(True)
            form.addWidget(note)
        content = QSplitter(Qt.Orientation.Horizontal)
        content.setChildrenCollapsible(False)
        form.addWidget(content, 1)
        self.preview = CalibrationImage(self.frame)
        self.preview.clicked.connect(self.on_image_clicked)
        content.addWidget(self.preview)
        self.table = QTableWidget(len(CALIBRATION_POINTS), 8)
        self.table.setHorizontalHeaderLabels(
            ["X (mm)", "Y (mm)", "u", "v", "적합 mm", "검증 mm", "ΔX mm", "ΔY mm"]
        )
        for col in (6, 7):
            self.table.horizontalHeaderItem(col).setToolTip("변환한 로봇 좌표 − 기준 로봇 좌표")
        self.table.horizontalHeader().setMinimumSectionSize(44)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setCurrentCell(0, 0)
        content.addWidget(self.table)
        content.setSizes([560, 430])

        controls = QHBoxLayout()
        form.addLayout(controls)
        self.auto_center = QCheckBox("마커 중심 자동 맞춤")
        self.auto_center.setChecked(True)
        self.auto_center.setToolTip(
            "Shift를 누르고 클릭하면 해당 점은 클릭 위치 그대로 입력됩니다."
        )
        for label, callback in (
            ("ArUco 자동 보정", self.auto_calibrate),
            ("선택 행 클릭 초기화", self.clear_point),
            ("계산", self.calculate),
        ):
            button = QPushButton(label)
            button.setAutoDefault(False)
            button.clicked.connect(callback)
            controls.addWidget(button)
        options = QHBoxLayout()
        form.addLayout(options)
        options.addWidget(self.auto_center)
        options.addWidget(QLabel("허용 오차 (mm)"))
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(0.01, 1000.0)
        self.tolerance.setValue(3.0)
        self.tolerance.valueChanged.connect(self.invalidate_result)
        options.addWidget(self.tolerance)
        options.addStretch()

        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.verify = QCheckBox("검증 클릭 (XY 표시만)")
        self.verify.setEnabled(self.previous_mapper is not None)
        actions.addWidget(self.verify)
        actions.addStretch()
        self.save_button = QPushButton("저장")
        self.save_button.setAutoDefault(False)
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save)
        actions.addWidget(self.save_button)
        close = QPushButton("닫기")
        close.setAutoDefault(False)
        close.clicked.connect(self.reject)
        actions.addWidget(close)
        self.status = QLabel("마커는 같은 작업 평면 위에 두고 작업 영역 전체에 분산하세요.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        for row, (x, y) in enumerate(CALIBRATION_POINTS):
            for col, value in enumerate((f"{x:g}", f"{y:g}", "", "", "", "", "", "")):
                self.set_readonly(row, col, value)
        fit_to_screen(self, 1050, 650)

    def set_readonly(self, row, col, value):
        item = QTableWidgetItem(value)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(row, col, item)

    def invalidate_result(self, *_):
        if self.result is not None:
            self.status.setText("입력이 바뀌었습니다. 다시 계산하세요.")
            for row in range(self.table.rowCount()):
                for col in range(4, self.table.columnCount()):
                    self.set_readonly(row, col, "")
        self.result = None
        self.save_button.setEnabled(False)
        if self.previous_mapper is None:
            self.verify.setChecked(False)
            self.verify.setEnabled(False)

    def show_points(self):
        image = self.frame.copy()
        tags = {row: marker_id for marker_id, row in ARUCO_ROWS.items()} if self.aruco_mode else {}
        for row, (u, v) in self.pixels.items():
            pos = (round(u), round(v))
            cv2.drawMarker(image, pos, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            label = f"{row + 1} (ID {tags[row]})" if row in tags else str(row + 1)
            cv2.putText(
                image,
                label,
                (pos[0] + 8, pos[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
        self.preview.show_frame(image)

    def auto_calibrate(self):
        self.invalidate_result()
        try:
            pixels = detect_aruco_points(self.gray)
        except (AttributeError, ValueError, cv2.error) as exc:
            self.status.setText(str(exc))
            return
        self.pixels = pixels
        self.aruco_mode = True
        self.verify.setChecked(False)
        for row in range(self.table.rowCount()):
            point = pixels.get(row)
            for col in (2, 3):
                self.set_readonly(row, col, f"{point[col - 2]:.1f}" if point else "")
        self.show_points()
        self.calculate()

    def on_image_clicked(self, u, v, manual=False):
        if self.verify.isChecked():
            mapper = self.result[0] if self.result is not None else self.previous_mapper
            if mapper is not None:
                x, y = mapper.to_robot([(u, v)])[0]
                self.status.setText(f"검증 픽셀 ({u:.1f}, {v:.1f}) → 로봇 ({x:.2f}, {y:.2f}) mm")
            return
        row = self.table.currentRow()
        if row < 0:
            return
        self.invalidate_result()
        self.aruco_mode = False
        auto = self.auto_center.isChecked() and not manual
        x, y = refine_click(self.gray, u, v) if auto else (u, v)
        self.pixels[row] = (x, y)
        self.set_readonly(row, 2, f"{x:.1f}")
        self.set_readonly(row, 3, f"{y:.1f}")
        self.show_points()
        mode = "자동 중심" if auto else "수동 클릭"
        self.status.setText(f"{row + 1}번 {mode}: ({u:.1f}, {v:.1f}) → ({x:.1f}, {y:.1f}) px")
        if row + 1 < self.table.rowCount():
            self.table.setCurrentCell(row + 1, 0)

    def clear_point(self):
        row = self.table.currentRow()
        if row in self.pixels:
            del self.pixels[row]
            self.invalidate_result()
            if row in ARUCO_REQUIRED.values():
                self.aruco_mode = False
            self.set_readonly(row, 2, "")
            self.set_readonly(row, 3, "")
            self.show_points()

    def calculate(self):
        self.invalidate_result()
        markers = [marker for marker, row in ARUCO_ROWS.items() if row in self.pixels]
        rows = (
            [ARUCO_ROWS[marker] for marker in markers]
            if self.aruco_mode
            else range(len(CALIBRATION_POINTS))
        )
        partial_aruco = self.aruco_mode and len(markers) < len(ARUCO_ROWS)
        validation = None
        try:
            if self.aruco_mode and any(marker not in markers for marker in ARUCO_REQUIRED):
                raise ValueError("ArUco ID 0~4가 필요합니다.")
            if any(row not in self.pixels for row in rows):
                raise ValueError("1번부터 9번까지 마커를 모두 클릭하세요.")
            pixels = [self.pixels[row] for row in rows]
            points = [CALIBRATION_POINTS[row] for row in rows]
            if len(set(pixels)) != len(pixels):
                raise ValueError("중복 좌표가 있습니다. 각 행에 다른 마커를 지정하세요.")
            if self.aruco_mode:
                check_aruco_layout(pixels)
            if partial_aruco:
                H, _, _ = compute_homography(pixels[:4], points[:4])
                mapper = PixelToRobot(H)
                residuals = mapper.to_robot(pixels) - points
                fit = np.linalg.norm(residuals, axis=1)
                loo = np.array([])
                edge_count = len(markers) - len(ARUCO_REQUIRED)
                criterion = f"4점 보정 · 검증 최대 (가장자리 {edge_count}/4)"
                checks = [None] * 4 + fit[4:].tolist()
                method = "aruco_center_edge_holdout" if edge_count else "aruco_center_holdout"
            else:
                H, fit, residuals = compute_homography_residuals(pixels, points)
                mapper = PixelToRobot(H)
                loo = np.linalg.norm(residuals, axis=1)
                checks = loo.tolist()
                criterion = "9점 교차검증 최대"
                method = "aruco_9point_loo"
            if not all(np.isfinite(values).all() for values in (mapper.H, fit, residuals)):
                raise ValueError("변환이나 오차 계산 실패. 마커를 작업 영역 전체에 분산하세요.")
            worst = max(check for check in checks if check is not None)
            if self.aruco_mode:
                validation = {
                    "method": method,
                    "dictionary": "DICT_4X4_50",
                    "square_mm": 25,
                    "marker_mm": 18,
                    "point_numbers": [row + 1 for row in rows],
                    "marker_ids": markers,
                    "center_error_mm": round(checks[4], 2),
                    "holdout_errors": [
                        {
                            "marker_id": marker,
                            "point_number": rows[i] + 1,
                            "delta_x_mm": round(float(residuals[i, 0]), 2),
                            "delta_y_mm": round(float(residuals[i, 1]), 2),
                            "error_mm": round(checks[i], 2),
                        }
                        for i, marker in enumerate(markers)
                        if checks[i] is not None
                    ],
                }
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            self.status.setText(str(exc))
            return
        for i, (row, fit_error, check) in enumerate(zip(rows, fit, checks, strict=True)):
            fit_label = "—" if partial_aruco and check is not None else f"{fit_error:.2f}"
            self.set_readonly(row, 4, fit_label)
            self.set_readonly(row, 5, "—" if check is None else f"{check:.2f}")
            if check is not None:
                self.set_readonly(row, 6, f"{residuals[i, 0]:+.2f}")
                self.set_readonly(row, 7, f"{residuals[i, 1]:+.2f}")
        passed = worst <= self.tolerance.value()
        verdict = "저장 가능" if passed else "허용 오차 초과"
        self.status.setText(f"{criterion} {worst:.2f} mm · {verdict}")
        self.result = mapper, pixels, points, fit, loo, validation
        self.verify.setEnabled(True)
        self.save_button.setEnabled(passed)

    def save(self):
        if self.result is None or not self.save_button.isEnabled():
            return
        mapper, pixels, points, fit, loo, validation = self.result
        try:
            save_result(
                mapper.H,
                pixels,
                points,
                fit,
                loo,
                self.frame,
                self.camera_index,
                validation=validation,
            )
        except (OSError, cv2.error) as exc:
            self.status.setText(f"저장 실패: {exc}")
            return
        self.accept()
