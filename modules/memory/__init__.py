from modules.memory.exceptions import (
    MemoryConsentError,
    MemoryError,
    MemoryMigrationError,
    MemoryNotFoundError,
    MemoryStorageError,
    MemoryValidationError,
    SecretDetectedError,
)
from modules.memory.migrations import SQLiteMigrationRunner, discover_migrations
from modules.memory.models import (
    MemoryCandidate,
    MemoryConsentSettings,
    MemoryEntry,
    MemoryMetadataRecord,
    MemoryStats,
    MessageRecord,
    SessionRecord,
    UserPreference,
    VALID_MEMORY_CATEGORIES,
    VALID_MESSAGE_ROLES,
    VALID_PREFERENCE_TYPES,
)
from modules.memory.repository import MemoryRepository
from modules.memory.security import (
    REDACTED_PLACEHOLDER,
    assert_no_secrets,
    assert_safe_key_value,
    detect_secret_kind,
    redact_secrets,
)
from modules.memory.selector import MemorySelector
from modules.memory.service import MemoryService
from modules.memory.sqlite_repository import SQLiteMemoryRepository


__all__ = [
    "MemoryCandidate",
    "MemoryConsentError",
    "MemoryConsentSettings",
    "MemoryEntry",
    "MemoryError",
    "MemoryMetadataRecord",
    "MemoryMigrationError",
    "MemoryNotFoundError",
    "MemoryRepository",
    "MemorySelector",
    "MemoryService",
    "MemoryStats",
    "MemoryStorageError",
    "MemoryValidationError",
    "MessageRecord",
    "REDACTED_PLACEHOLDER",
    "SQLiteMemoryRepository",
    "SQLiteMigrationRunner",
    "SecretDetectedError",
    "SessionRecord",
    "UserPreference",
    "VALID_MEMORY_CATEGORIES",
    "VALID_MESSAGE_ROLES",
    "VALID_PREFERENCE_TYPES",
    "assert_no_secrets",
    "assert_safe_key_value",
    "detect_secret_kind",
    "discover_migrations",
    "redact_secrets",
]
