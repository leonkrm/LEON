import hashlib
import io
from pathlib import Path
import warnings

from PIL import Image, ImageFile, UnidentifiedImageError

from modules.vision.exceptions import (
    CorruptedImageError,
    ImageTooLargeError,
    UnsupportedImageFormatError,
)
from modules.vision.types import (
    FORMAT_MIME_TYPES,
    ImageFormat,
    ImageMetadata,
    ImageResourceLimits,
    LoadedImage,
)


SUPPORTED_EXTENSIONS: dict[str, ImageFormat] = {
    ".png": ImageFormat.PNG,
    ".jpg": ImageFormat.JPEG,
    ".jpeg": ImageFormat.JPEG,
    ".webp": ImageFormat.WEBP,
}

_UNSUPPORTED_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"BM",  # BMP
    b"GIF87a",
    b"GIF89a",
    b"II*\x00",  # TIFF LE
    b"MM\x00*",  # TIFF BE
    b"%PDF-",
    b"<svg",
    b"<?xml",
    b"\x00\x00\x01\x00",  # ICO
)


def _detect_magic_format(data: bytes) -> ImageFormat | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ImageFormat.PNG
    if data.startswith(b"\xff\xd8\xff"):
        return ImageFormat.JPEG
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ImageFormat.WEBP
    return None


def _looks_like_unsupported_format(data: bytes) -> bool:
    stripped = data.lstrip()
    for prefix in _UNSUPPORTED_MAGIC_PREFIXES:
        if data.startswith(prefix) or stripped.startswith(prefix):
            return True
    if b"<svg" in stripped[:256].lower():
        return True
    return False


def _compute_orientation(width: int, height: int) -> str:
    if width > height:
        return "landscape"
    if height > width:
        return "portrait"
    return "square"


class ImageLoader:
    """Validates image format, byte/pixel bounds, and structural integrity."""

    def __init__(self, limits: ImageResourceLimits | None = None) -> None:
        self.limits = limits or ImageResourceLimits()

    def load_file(self, path: str | Path) -> LoadedImage:
        file_path = Path(path)
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"Image file not found: {file_path}")

        size = file_path.stat().st_size
        if size == 0:
            raise CorruptedImageError(f"Image file is empty: {file_path.name}")
        if size > self.limits.max_file_size_bytes:
            raise ImageTooLargeError(
                f"Image file '{file_path.name}' is {size} bytes, exceeding "
                f"limit of {self.limits.max_file_size_bytes} bytes"
            )

        raw = file_path.read_bytes()
        return self.load_bytes(raw, filename=file_path.name, source=str(file_path))

    def load_bytes(
        self,
        raw_bytes: bytes,
        *,
        filename: str | None = None,
        source: str = "bytes",
    ) -> LoadedImage:
        if not raw_bytes:
            raise CorruptedImageError("Image data cannot be empty")

        size = len(raw_bytes)
        if size > self.limits.max_file_size_bytes:
            raise ImageTooLargeError(
                f"Image size {size} bytes exceeds maximum limit of "
                f"{self.limits.max_file_size_bytes} bytes"
            )

        ext = Path(filename).suffix.lower() if filename else ""
        if ext and ext not in SUPPORTED_EXTENSIONS:
            raise UnsupportedImageFormatError(
                f"Unsupported image extension '{ext}'. "
                f"Supported formats: png, jpeg, webp"
            )

        detected_format = _detect_magic_format(raw_bytes)
        if detected_format is None:
            if _looks_like_unsupported_format(raw_bytes):
                raise UnsupportedImageFormatError(
                    "Unsupported image format detected from file header. "
                    "Supported formats: png, jpeg, webp"
                )
            raise CorruptedImageError(
                "Invalid or corrupted image header: expected PNG, JPEG, or WEBP"
            )

        # Strict Pillow verification & full pixel decode (decompression-bomb guarded)
        prev_max_pixels = Image.MAX_IMAGE_PIXELS
        prev_truncated = ImageFile.LOAD_TRUNCATED_IMAGES
        try:
            Image.MAX_IMAGE_PIXELS = self.limits.max_pixels
            ImageFile.LOAD_TRUNCATED_IMAGES = False

            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    width, height = img.size
                    mode = img.mode
                    pil_format = (img.format or "").lower()

                    if width <= 0 or height <= 0:
                        raise CorruptedImageError("Image has invalid dimensions")
                    if width > self.limits.max_width or height > self.limits.max_height:
                        raise ImageTooLargeError(
                            f"Image dimensions {width}x{height} exceed maximum "
                            f"{self.limits.max_width}x{self.limits.max_height}"
                        )
                    if width * height > self.limits.max_pixels:
                        raise ImageTooLargeError(
                            f"Image pixel count ({width * height}) exceeds maximum "
                            f"{self.limits.max_pixels} pixels"
                        )

                    if pil_format == "jpg":
                        pil_format = "jpeg"
                    if pil_format not in {"png", "jpeg", "webp"}:
                        raise UnsupportedImageFormatError(
                            f"Unsupported decoded image format '{pil_format}'"
                        )

                    img.verify()

                # Re-open and force full pixel decode to catch mid-stream corruption
                with Image.open(io.BytesIO(raw_bytes)) as img_decode:
                    img_decode.load()

        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
            raise ImageTooLargeError(
                f"Image exceeds safe pixel decompression limit ({self.limits.max_pixels} px)"
            ) from error
        except (ImageTooLargeError, UnsupportedImageFormatError, CorruptedImageError):
            raise
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
            raise CorruptedImageError(
                f"Corrupted or truncated {detected_format.value.upper()} image: {error}"
            ) from error
        finally:
            Image.MAX_IMAGE_PIXELS = prev_max_pixels
            ImageFile.LOAD_TRUNCATED_IMAGES = prev_truncated

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        aspect_ratio = round(width / height, 4)
        metadata = ImageMetadata(
            width=width,
            height=height,
            format=detected_format,
            mime_type=FORMAT_MIME_TYPES[detected_format],
            mode=mode,
            size_bytes=size,
            sha256=sha256,
            filename=filename,
            aspect_ratio=aspect_ratio,
            orientation=_compute_orientation(width, height),
        )
        return LoadedImage(raw_bytes=raw_bytes, metadata=metadata, source=source)
