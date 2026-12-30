from abc import ABC, abstractmethod
from collections import Counter
import io
import math

from PIL import Image

from modules.vision.types import LoadedImage, VisualFeatures


class VisualFeatureExtractor(ABC):
    """Contract for extracting structured visual features from an image."""

    @abstractmethod
    def extract(self, image: LoadedImage) -> VisualFeatures:
        """Extract visual features from a validated LoadedImage."""


class LocalImageFeatureExtractor(VisualFeatureExtractor):
    """Zero-VRAM deterministic visual feature extractor built on Pillow."""

    def __init__(self, *, sample_size: int = 128, top_colors: int = 4) -> None:
        self.sample_size = max(16, sample_size)
        self.top_colors = max(1, top_colors)

    def extract(self, image: LoadedImage) -> VisualFeatures:
        with Image.open(io.BytesIO(image.raw_bytes)) as img:
            has_alpha = "A" in img.getbands()
            rgb = img.convert("RGB")
            rgb.thumbnail((self.sample_size, self.sample_size))
            if hasattr(rgb, "get_flattened_data"):
                pixels = list(rgb.get_flattened_data())
            else:
                pixels = list(rgb.getdata())

        count = max(1, len(pixels))
        sum_r = sum(p[0] for p in pixels)
        sum_g = sum(p[1] for p in pixels)
        sum_b = sum(p[2] for p in pixels)
        mean_r = round(sum_r / count, 2)
        mean_g = round(sum_g / count, 2)
        mean_b = round(sum_b / count, 2)

        luminances = [
            (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
            for r, g, b in pixels
        ]
        brightness = round(sum(luminances) / count, 4)
        variance = sum((lum - brightness) ** 2 for lum in luminances) / count
        contrast = round(math.sqrt(variance), 4)

        # Quantize colors to 32-step buckets to find dominant palette reliably
        buckets: Counter[tuple[int, int, int]] = Counter(
            ((r // 32) * 32, (g // 32) * 32, (b // 32) * 32)
            for r, g, b in pixels
        )
        dominant_colors = tuple(
            f"#{r:02x}{g:02x}{b:02x}"
            for (r, g, b), _ in buckets.most_common(self.top_colors)
        )

        tags: list[str] = [image.metadata.orientation, image.metadata.format.value]
        if brightness < 0.28:
            tags.append("dark-scene")
        elif brightness > 0.72:
            tags.append("bright-scene")
        else:
            tags.append("balanced-lighting")

        if contrast > 0.24:
            tags.append("high-contrast")
        elif contrast < 0.08:
            tags.append("low-contrast")

        if has_alpha:
            tags.append("transparent-channel")

        return VisualFeatures(
            dominant_colors=dominant_colors,
            mean_rgb=(mean_r, mean_g, mean_b),
            brightness=brightness,
            contrast=contrast,
            aspect_ratio=image.metadata.aspect_ratio,
            orientation=image.metadata.orientation,
            has_alpha=has_alpha,
            tags=tuple(tags),
        )
