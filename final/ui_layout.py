"""메인 창과 캘리브레이션 창의 공간 관리."""

from PyQt6.QtWidgets import QFrame, QScrollArea


def scrollable(widget):
    pane = QScrollArea()
    pane.setFrameShape(QFrame.Shape.NoFrame)
    pane.setWidgetResizable(True)
    pane.setWidget(widget)
    return pane


def fit_to_screen(window, preferred_width, preferred_height):
    parent = window.parentWidget()
    screen = (parent if parent is not None else window).screen()
    available = screen.availableGeometry()
    # 작업 표시줄을 제외한 영역에서 창 테두리와 제목 표시줄 공간을 남긴다.
    width = min(preferred_width, max(1, available.width() - 32))
    height = min(preferred_height, max(1, available.height() - 64))
    window.resize(width, height)
    window.move(
        available.x() + (available.width() - window.width()) // 2,
        available.y() + (available.height() - window.height()) // 2,
    )
