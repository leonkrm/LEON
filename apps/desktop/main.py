import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from apps.desktop.main_window import LeonMainWindow


def create_application(argv: list[str] | None = None) -> QApplication:
    # Respect native Wayland on Fedora GNOME unless overridden (e.g. offscreen tests).
    if (
        "QT_QPA_PLATFORM" not in os.environ
        and os.environ.get("XDG_SESSION_TYPE") == "wayland"
    ):
        os.environ["QT_QPA_PLATFORM"] = "wayland"

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication(argv if argv is not None else sys.argv)


def main(argv: list[str] | None = None) -> int:
    qt_app = create_application(argv)
    qt_app.setApplicationName("LEON")
    qt_app.setOrganizationName("LEON")

    window = LeonMainWindow()
    window.show()
    return qt_app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
