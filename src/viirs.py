from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

"""VIIRS Nighttime Lights (VNL) annual radiance features.

The annual composite is freely available from the Colorado School of Mines
EOG archive.  This module samples a local GeoTIFF at point locations.
"""


def _maybe_rasterio() -> Any:
    try:
        import rasterio
        from rasterio.sample import sample_gen
        return rasterio, sample_gen
    except ImportError as exc:
        raise ImportError(
            "viirs module requires rasterio. Install: pip install rasterio>=1.3.0"
        ) from exc


def viirs_radiance_at_points(
    points: pd.DataFrame,
    tif_path: Path | str,
    value_col: str = "nightlight",
) -> pd.DataFrame:
    """Sample a VIIRS nighttime-lights raster at point locations.

    ``points`` must contain ``lat`` and ``lon`` and optionally ``point_id``.
    Returns a copy with an added ``value_col`` column.  Negative/fill values
    are clipped to zero.
    """
    rasterio, sample_gen = _maybe_rasterio()
    tif_path = Path(tif_path)
    result = points.copy()
    coords = [
        (float(lon), float(lat)) for lat, lon in zip(points["lat"], points["lon"])
    ]
    with rasterio.open(tif_path) as src:
        values = list(sample_gen(src, coords))
    radiance = np.array([float(v[0]) if v[0] is not None else 0.0 for v in values])
    radiance = np.where(radiance < 0, 0.0, radiance)
    result[value_col] = radiance
    return result
