from __future__ import annotations

from pathlib import Path
from typing import Any

import pandera.pandas as pa
import yaml
from pandera import Check
from pandera.pandas import Column

"""Load frozen execution constants."""


_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "frozen_constants.yaml"


def load_constants(path: str | Path = _DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the frozen execution constants used by notebooks and helpers."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


_CFG = load_constants()

#: Earth radius in kilometres, loaded from ``configs/frozen_constants.yaml``.
EARTH_RADIUS_KM: float = float(_CFG.get("constants", {}).get("earth_radius_km", 6371.0))

#: Ingestion tuning constants, loaded from ``configs/frozen_constants.yaml``.
INGESTION_OPENAQ_MAX_PAGES: int = int(_CFG.get("ingestion", {}).get("openaq_max_pages", 1000))

#: Label-building constants, loaded from ``configs/frozen_constants.yaml``.
LABEL_DAILY_VALID_MIN_HOURS: int = int(_CFG.get("label", {}).get("daily_valid_min_hours", 18))


"""Pandera schemas for source data."""


_PM25_BOUNDS = _CFG["label"]["pm25_bounds"]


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
