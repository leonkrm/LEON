#!/usr/bin/env python3
"""Launch LEON Desktop application (Fedora 45 GNOME Wayland)."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _ensure_project_root_on_path() -> str:
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root_str


_ensure_project_root_on_path()

from apps.desktop.main import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
