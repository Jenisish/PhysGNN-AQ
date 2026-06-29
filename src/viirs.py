from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

"""VIIRS Nighttime Lights (VNL) annual radiance features.

The annual composite is freely available from the Colorado School of Mines
EOG archive.  This module samples the raster at point locations.  Download
the GeoTIFF once and reuse it; the helper below fetches the V2.1 2023 global
average_masked product if no local file is provided.

Source: https://eogdata.mines.edu/nighttime_light/annual/v21/
"""


VNL_V21_2023_URL = (
    "https://eogdata.mines.edu/nighttime_light/annual/v21/2023/"
    "VNL_v21_npp_2023_global_vcmcfg_c202402081600.average_masked.dat.tif.gz"
)


def _maybe_rasterio() -> Any:
    try:
        import rasterio
        from rasterio.sample import sample_gen
        return rasterio, sample_gen
    except ImportError as exc:
        raise ImportError(
            "viirs module requires rasterio. Install: pip install rasterio>=1.3.0"
        ) from exc


def download_viirs_raster(
    url: str = VNL_V21_2023_URL,
    output_path: Path | str = "data/raw/viirs/vnl_2023.tif.gz",
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download the VIIRS annual raster if it does not already exist."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return output_path
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with output_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
    return output_path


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
