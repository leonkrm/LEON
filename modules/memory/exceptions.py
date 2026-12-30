class MemoryError(RuntimeError):
    """Base exception for all Persistent Memory errors."""


class MemoryStorageError(MemoryError):
    """Raised when the underlying storage is unavailable or corrupted."""


class MemoryMigrationError(MemoryStorageError):
    """Raised when database schema migration fails."""


class MemoryNotFoundError(MemoryError):
    """Raised when a requested session, preference, or memory does not exist."""


class MemoryValidationError(MemoryError):
    """Raised when memory input fails validation rules."""


class SecretDetectedError(MemoryValidationError):
    """Raised when plaintext secret material is rejected from persistence."""


class MemoryConsentError(MemoryError):
    """Raised when a memory operation is blocked by user consent settings."""
