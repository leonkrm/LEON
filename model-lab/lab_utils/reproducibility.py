from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any


def set_global_seed(seed: int) -> None:
    """Set deterministic seed for Python stdlib randomness."""
    random.seed(seed)


def canonical_json_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest of a JSON-serializable structure."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_experiment_artifacts(
    output_dir: str | Path,
    *,
    experiment_name: str,
    config: dict[str, Any],
    results: dict[str, Any],
) -> tuple[Path, Path]:
    """Persist reproducible experiment configuration and observed results."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    config_payload = {
        "experiment": experiment_name,
        "config_sha256": canonical_json_hash(config),
        "config": config,
    }
    results_payload = {
        "experiment": experiment_name,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": config_payload["config_sha256"],
        "results": results,
    }

    config_path = folder / "config.json"
    results_path = folder / "results.json"
    config_path.write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    results_path.write_text(
        json.dumps(results_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return config_path, results_path
