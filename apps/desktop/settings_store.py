from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import stat
import uuid


DEFAULT_SETTINGS_PATH = (
    Path.home() / ".config" / "leon" / "desktop_settings.json"
)


@dataclass
class DesktopSettings:
    """Client-only UI settings (no AI, memory, or routing business logic)."""

    api_base_url: str = "http://127.0.0.1:8000"
    theme: str = "dark"
    window_width: int = 1280
    window_height: int = 820
    last_session_id: str | None = None
    auto_speak_responses: bool = False
    require_wake_word: bool = False
    request_timeout: float = 180.0


class DesktopSettingsStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH

    def load(self) -> DesktopSettings:
        if not self.path.exists():
            return DesktopSettings()

        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return DesktopSettings()

        if not isinstance(raw, dict):
            return DesktopSettings()

        theme = str(raw.get("theme", "dark")).strip().lower()
        if theme not in {"dark", "light"}:
            theme = "dark"

        return DesktopSettings(
            api_base_url=str(
                raw.get("api_base_url", "http://127.0.0.1:8000")
            ).strip().rstrip("/")
            or "http://127.0.0.1:8000",
            theme=theme,
            window_width=max(900, int(raw.get("window_width", 1280))),
            window_height=max(620, int(raw.get("window_height", 820))),
            last_session_id=(
                str(raw["last_session_id"]).strip()
                if raw.get("last_session_id")
                else None
            ),
            auto_speak_responses=bool(raw.get("auto_speak_responses", False)),
            require_wake_word=bool(raw.get("require_wake_word", False)),
            request_timeout=max(5.0, float(raw.get("request_timeout", 180.0))),
        )

    def save(self, settings: DesktopSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            resolved_dir = self.path.parent.resolve()
            st = resolved_dir.stat()
            if (
                stat.S_ISDIR(st.st_mode)
                and (not hasattr(os, "getuid") or st.st_uid == os.getuid())
                and not (st.st_mode & stat.S_ISVTX)
                and resolved_dir
                not in {Path("/"), Path("/tmp").resolve(), Path.home().resolve()}
            ):
                os.chmod(resolved_dir, 0o700)
        except OSError:
            pass

        payload = json.dumps(asdict(settings), indent=2, ensure_ascii=False)
        tmp_path = (
            self.path.parent
            / f".{self.path.name}.{uuid.uuid4().hex[:6]}.tmp"
        )
        fd = os.open(str(tmp_path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, self.path)
            os.chmod(self.path, 0o600)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
