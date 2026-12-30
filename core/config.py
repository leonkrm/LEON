from dataclasses import dataclass
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from core.security.permissions import audit_private_file_permissions


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    app_name: str = "LEON"
    env: str = "development"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:8b"
    ollama_timeout: float = 180.0
    max_conversation_messages: int = 20
    max_sessions: int = 1000
    max_context_chars: int = 16000
    memory_db_path: str = "data/leon_memory.db"
    knowledge_db_path: str = "data/leon_knowledge.db"
    knowledge_max_file_mb: int = 50
    agent_workspace_path: str = "."
    models_config_path: str = "configs/models.yaml"
    languages_config_path: str = "configs/languages.yaml"
    vision_model: str = "qwen2.5vl:7b"
    vision_max_image_mb: int = 10
    api_bind_host: str = "127.0.0.1"
    allow_lan_access: bool = False
    api_auth_token: str | None = None
    max_request_body_bytes: int = 16 * 1024 * 1024
    backup_dir_path: str = "data/backups"

    def __post_init__(self) -> None:
        if not self.app_name.strip():
            raise ValueError("LEON_APP_NAME cannot be empty")
        if not self.ollama_base_url.strip():
            raise ValueError("OLLAMA_BASE_URL cannot be empty")
        if not self.ollama_model.strip():
            raise ValueError("OLLAMA_MODEL cannot be empty")
        if self.ollama_timeout <= 0:
            raise ValueError("OLLAMA_TIMEOUT must be positive")
        if self.max_conversation_messages < 2:
            raise ValueError("LEON_MAX_MESSAGES must be at least 2")
        if self.max_sessions < 1:
            raise ValueError("LEON_MAX_SESSIONS must be at least 1")
        if self.max_context_chars < 200:
            raise ValueError("LEON_MAX_CONTEXT_CHARS must be at least 200")
        if not self.memory_db_path.strip():
            raise ValueError("LEON_MEMORY_DB_PATH cannot be empty")
        if not self.knowledge_db_path.strip():
            raise ValueError("LEON_KNOWLEDGE_DB_PATH cannot be empty")
        if self.knowledge_max_file_mb < 1:
            raise ValueError("LEON_KNOWLEDGE_MAX_FILE_MB must be at least 1")
        if not self.agent_workspace_path.strip():
            raise ValueError("LEON_AGENT_WORKSPACE cannot be empty")
        if not self.models_config_path.strip():
            raise ValueError("LEON_MODELS_CONFIG cannot be empty")
        if not self.languages_config_path.strip():
            raise ValueError("LEON_LANGUAGES_CONFIG cannot be empty")
        if not self.vision_model.strip():
            raise ValueError("LEON_VISION_MODEL cannot be empty")
        if self.vision_max_image_mb < 1:
            raise ValueError("LEON_VISION_MAX_IMAGE_MB must be at least 1")
        if not self.api_bind_host.strip():
            raise ValueError("LEON_API_HOST cannot be empty")
        if self.max_request_body_bytes < 1024:
            raise ValueError("LEON_MAX_REQUEST_MB must yield at least 1024 bytes")
        if not self.backup_dir_path.strip():
            raise ValueError("LEON_BACKUP_DIR cannot be empty")

        is_loopback = self.api_bind_host.strip().lower() in {
            "127.0.0.1",
            "::1",
            "localhost",
        }
        if not is_loopback and not self.allow_lan_access:
            raise ValueError(
                "Binding LEON API to a non-loopback host requires "
                "LEON_ALLOW_LAN=true and a strong LEON_API_TOKEN"
            )
        if self.allow_lan_access:
            if not self.api_auth_token or len(self.api_auth_token.strip()) < 16:
                raise ValueError(
                    "LEON_ALLOW_LAN=true requires LEON_API_TOKEN of at least 16 characters"
                )

    @property
    def resolved_memory_db_path(self) -> str:
        raw = self.memory_db_path.strip()
        if raw == ":memory:":
            return raw
        path = Path(raw)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return str(path)

    @property
    def resolved_knowledge_db_path(self) -> str:
        raw = self.knowledge_db_path.strip()
        if raw == ":memory:":
            return raw
        path = Path(raw)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return str(path)

    @property
    def resolved_agent_workspace_path(self) -> Path:
        path = Path(self.agent_workspace_path.strip())
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    @property
    def resolved_models_config_path(self) -> Path:
        path = Path(self.models_config_path.strip())
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    @property
    def resolved_languages_config_path(self) -> Path:
        path = Path(self.languages_config_path.strip())
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    @property
    def resolved_backup_dir_path(self) -> Path:
        path = Path(self.backup_dir_path.strip())
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path


def _parse_bool_env(name: str, default: str = "false") -> bool:
    raw = os.getenv(name, default).strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"{name} must be a boolean ('true' or 'false')")


def _parse_float_env(name: str, default: str) -> float:
    raw_value = os.getenv(name, default)
    try:
        return float(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a valid number") from error


def _parse_int_env(name: str, default: str) -> int:
    raw_value = os.getenv(name, default)
    try:
        return int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a valid integer") from error


def load_settings(
    *,
    load_env_file: bool = True,
    env_file_path: Path | None = None,
) -> Settings:
    if load_env_file:
        target_env = env_file_path if env_file_path is not None else (PROJECT_ROOT / ".env")
        perm_warning = audit_private_file_permissions(target_env)
        if perm_warning:
            logger.warning("%s", perm_warning)
        load_dotenv(target_env, override=False)

    return Settings(
        app_name=os.getenv("LEON_APP_NAME", "LEON").strip(),
        env=os.getenv("LEON_ENV", "development").strip(),
        ollama_base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://127.0.0.1:11434",
        ).strip().rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:8b").strip(),
        ollama_timeout=_parse_float_env("OLLAMA_TIMEOUT", "180"),
        max_conversation_messages=_parse_int_env("LEON_MAX_MESSAGES", "20"),
        max_sessions=_parse_int_env("LEON_MAX_SESSIONS", "1000"),
        max_context_chars=_parse_int_env("LEON_MAX_CONTEXT_CHARS", "16000"),
        memory_db_path=os.getenv(
            "LEON_MEMORY_DB_PATH",
            "data/leon_memory.db",
        ).strip(),
        knowledge_db_path=os.getenv(
            "LEON_KNOWLEDGE_DB_PATH",
            "data/leon_knowledge.db",
        ).strip(),
        knowledge_max_file_mb=_parse_int_env("LEON_KNOWLEDGE_MAX_FILE_MB", "50"),
        agent_workspace_path=os.getenv("LEON_AGENT_WORKSPACE", ".").strip(),
        models_config_path=os.getenv(
            "LEON_MODELS_CONFIG",
            "configs/models.yaml",
        ).strip(),
        languages_config_path=os.getenv(
            "LEON_LANGUAGES_CONFIG",
            "configs/languages.yaml",
        ).strip(),
        vision_model=os.getenv(
            "LEON_VISION_MODEL",
            "qwen2.5vl:7b",
        ).strip(),
        vision_max_image_mb=_parse_int_env(
            "LEON_VISION_MAX_IMAGE_MB",
            "10",
        ),
        api_bind_host=os.getenv("LEON_API_HOST", "127.0.0.1").strip(),
        allow_lan_access=_parse_bool_env("LEON_ALLOW_LAN", "false"),
        api_auth_token=(
            os.getenv("LEON_API_TOKEN", "").strip() or None
        ),
        max_request_body_bytes=(
            _parse_int_env("LEON_MAX_REQUEST_MB", "16") * 1024 * 1024
        ),
        backup_dir_path=os.getenv("LEON_BACKUP_DIR", "data/backups").strip(),
    )
