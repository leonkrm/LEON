import io
import math
import struct
import wave

from modules.speech.exceptions import (
    AudioQualityError,
    AudioTooLongError,
    AudioTooShortError,
    SilenceDetectedError,
)
from modules.speech.models import AudioClip, AudioMetrics


def generate_pcm_wav(
    *,
    duration_seconds: float,
    sample_rate: int = 16000,
    frequency_hz: float = 440.0,
    amplitude: float = 0.25,
    channels: int = 1,
) -> bytes:
    """Generate a valid 16-bit PCM WAV buffer (useful for diagnostics and tests)."""
    total_frames = max(0, int(duration_seconds * sample_rate))
    max_int16 = 32767
    samples: list[int] = []

    for i in range(total_frames):
        if amplitude <= 0.0 or frequency_hz <= 0.0:
            val = 0
        else:
            raw = amplitude * math.sin(2.0 * math.pi * frequency_hz * (i / sample_rate))
            val = max(-max_int16, min(max_int16, int(raw * max_int16)))
        for _ in range(channels):
            samples.append(val)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        if samples:
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        else:
            wf.writeframes(b"")
    return buf.getvalue()


def inspect_wav_audio(
    wav_bytes: bytes,
    *,
    min_duration_seconds: float = 0.25,
    max_duration_seconds: float = 60.0,
    silence_rms_threshold: float = 0.005,
    max_clipping_ratio: float = 0.25,
    min_sample_rate: int = 8000,
) -> AudioMetrics:
    """Analyze a RIFF/WAVE audio buffer for duration, silence, clipping, and integrity."""
    if not wav_bytes or not wav_bytes.startswith(b"RIFF"):
        raise AudioQualityError("Invalid audio data: expected RIFF/WAVE format")

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            num_frames = wf.getnframes()
            raw_frames = wf.readframes(num_frames)
    except (wave.Error, EOFError, struct.error) as error:
        raise AudioQualityError(f"Corrupted WAV audio data: {error}") from error

    if channels < 1 or sample_rate <= 0 or sample_width not in {1, 2}:
        raise AudioQualityError(
            f"Unsupported WAV format (channels={channels}, rate={sample_rate}, width={sample_width})"
        )

    duration = num_frames / float(sample_rate)
    warnings: list[str] = []

    if sample_rate < min_sample_rate:
        warnings.append(
            f"Low sample rate ({sample_rate} Hz < {min_sample_rate} Hz) may reduce STT accuracy"
        )

    if sample_width == 2:
        sample_count = len(raw_frames) // 2
        if sample_count == 0:
            rms = 0.0
            peak = 0.0
            clipping_ratio = 0.0
        else:
            unpacked = struct.unpack(f"<{sample_count}h", raw_frames[: sample_count * 2])
            scale = 32768.0
            sq_sum = 0.0
            peak_int = 0
            clipped = 0
            for sample in unpacked:
                abs_s = abs(sample)
                if abs_s > peak_int:
                    peak_int = abs_s
                if abs_s >= 32500:
                    clipped += 1
                norm = sample / scale
                sq_sum += norm * norm
            rms = math.sqrt(sq_sum / sample_count)
            peak = peak_int / scale
            clipping_ratio = clipped / sample_count
    else:
        sample_count = len(raw_frames)
        if sample_count == 0:
            rms = 0.0
            peak = 0.0
            clipping_ratio = 0.0
        else:
            sq_sum = 0.0
            peak_norm = 0.0
            clipped = 0
            for byte in raw_frames:
                norm = (byte - 128) / 128.0
                abs_n = abs(norm)
                if abs_n > peak_norm:
                    peak_norm = abs_n
                if abs_n >= 0.98:
                    clipped += 1
                sq_sum += norm * norm
            rms = math.sqrt(sq_sum / sample_count)
            peak = peak_norm
            clipping_ratio = clipped / sample_count

    is_silence = rms < silence_rms_threshold
    is_too_short = duration < min_duration_seconds
    is_too_long = duration > max_duration_seconds
    is_clipped = clipping_ratio > max_clipping_ratio
    is_poor_quality = is_clipped or sample_rate < min_sample_rate

    if is_clipped:
        warnings.append(
            f"Severe audio clipping detected ({clipping_ratio:.1%} clipped samples)"
        )

    return AudioMetrics(
        duration_seconds=round(duration, 4),
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        rms_level=round(rms, 5),
        peak_level=round(peak, 5),
        clipping_ratio=round(clipping_ratio, 4),
        is_silence=is_silence,
        is_too_short=is_too_short,
        is_too_long=is_too_long,
        is_poor_quality=is_poor_quality,
        warnings=tuple(warnings),
    )


class AudioValidator:
    """Validates captured audio clips prior to STT processing."""

    def __init__(
        self,
        *,
        min_duration_seconds: float = 0.25,
        max_duration_seconds: float = 60.0,
        silence_rms_threshold: float = 0.005,
        max_clipping_ratio: float = 0.25,
        min_sample_rate: int = 8000,
        reject_poor_quality: bool = True,
    ) -> None:
        self.min_duration_seconds = min_duration_seconds
        self.max_duration_seconds = max_duration_seconds
        self.silence_rms_threshold = silence_rms_threshold
        self.max_clipping_ratio = max_clipping_ratio
        self.min_sample_rate = min_sample_rate
        self.reject_poor_quality = reject_poor_quality

    def validate(self, clip: AudioClip) -> AudioMetrics:
        metrics = inspect_wav_audio(
            clip.wav_bytes,
            min_duration_seconds=self.min_duration_seconds,
            max_duration_seconds=self.max_duration_seconds,
            silence_rms_threshold=self.silence_rms_threshold,
            max_clipping_ratio=self.max_clipping_ratio,
            min_sample_rate=self.min_sample_rate,
        )

        if metrics.is_too_short:
            raise AudioTooShortError(
                f"Audio recording too short ({metrics.duration_seconds:.2f}s < "
                f"{self.min_duration_seconds:.2f}s)"
            )
        if metrics.is_too_long:
            raise AudioTooLongError(
                f"Audio recording too long ({metrics.duration_seconds:.2f}s > "
                f"{self.max_duration_seconds:.2f}s)"
            )
        if metrics.is_silence:
            raise SilenceDetectedError(
                f"Silence detected in audio recording (RMS={metrics.rms_level:.5f})"
            )
        if self.reject_poor_quality and metrics.is_poor_quality:
            detail = "; ".join(metrics.warnings) or "poor signal quality"
            raise AudioQualityError(f"Unusable audio quality: {detail}")

        return metrics
