from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml
import pandera.pandas as pa
from pandera import Check
from pandera.pandas import Column

"""Load frozen execution constants."""




_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "frozen_constants.yaml"


def load_constants(path: str | Path = _DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the frozen execution constants used by notebooks and helpers."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _earth_radius_km(path: str | Path = _DEFAULT_CONFIG_PATH) -> float:
    """Return the configured Earth radius in kilometres."""
    cfg = load_constants(path)
    return float(cfg.get("constants", {}).get("earth_radius_km", 6371.0))


def _ingestion_int(name: str, default: int, path: str | Path = _DEFAULT_CONFIG_PATH) -> int:
    """Return an integer from the ``ingestion`` config section."""
    cfg = load_constants(path)
    return int(cfg.get("ingestion", {}).get(name, default))


def _label_int(name: str, default: int, path: str | Path = _DEFAULT_CONFIG_PATH) -> int:
    """Return an integer from the ``label`` config section."""
    cfg = load_constants(path)
    return int(cfg.get("label", {}).get(name, default))


#: Earth radius in kilometres, loaded from ``configs/frozen_constants.yaml``.
EARTH_RADIUS_KM: float = _earth_radius_km()

#: Ingestion tuning constants, loaded from ``configs/frozen_constants.yaml``.
INGESTION_OPENAQ_MAX_PAGES: int = _ingestion_int("openaq_max_pages", 1000)

#: Label-building constants, loaded from ``configs/frozen_constants.yaml``.
LABEL_DAILY_VALID_MIN_HOURS: int = _label_int("daily_valid_min_hours", 18)

"""Pandera schemas for source data."""





_PM25_BOUNDS = load_constants(
    Path(__file__).resolve().parent.parent / "configs" / "frozen_constants.yaml"
)["label"]["pm25_bounds"]



OPENAQ_PM25_SCHEMA = pa.DataFrameSchema(
    {
        "city": Column(str, nullable=True),
        "location_id": Column(str, nullable=True),
        "sensor_id": Column(str),
        "datetime_utc": Column(object),
        "lat": Column(float, Check.in_range(-90, 90), nullable=True),
        "lon": Column(float, Check.in_range(-180, 180), nullable=True),
        "pm25": Column(float, Check.in_range(_PM25_BOUNDS[0], _PM25_BOUNDS[1])),
        "unit": Column(str, Check.equal_to("ug/m3")),
    },
    coerce=True,
)
