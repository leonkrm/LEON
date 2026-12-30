class VisionError(Exception):
    """Base exception for all LEON Vision subsystem failures."""


class UnsupportedImageFormatError(VisionError):
    """Raised when an image has an unsupported file format or MIME type."""


class ImageTooLargeError(VisionError):
    """Raised when an image exceeds byte size or pixel dimension limits."""


class CorruptedImageError(VisionError):
    """Raised when image bytes are empty, truncated, or fail decoding."""


class VisionModelError(VisionError):
    """Raised when a vision model fails or returns an invalid response."""


class VisionModelUnavailableError(VisionModelError):
    """Raised when the vision model provider or target model is unavailable."""


class VisionTimeoutError(VisionModelError):
    """Raised when a vision model request exceeds the configured timeout."""


class VisionResourceLimitError(VisionError):
    """Raised when system RAM/VRAM or processing limits prevent execution."""


class CameraPermissionError(VisionError):
    """Raised when camera or stream access is attempted without explicit permission."""


class CVPipelineError(VisionError):
    """Raised when a computer vision pipeline stage fails."""
