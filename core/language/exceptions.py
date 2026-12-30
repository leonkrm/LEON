class LanguageError(ValueError):
    """Base error for language normalization, selection, and policy issues."""


class UnsupportedLanguageError(LanguageError):
    """Raised when a requested language is unknown or not enabled."""
