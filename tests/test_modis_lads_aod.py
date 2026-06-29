"""Tests for the free NASA LAADS MODIS MCD19A2 AOD ingestion module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.modis_lads_aod import latlon_to_modis_tile


@pytest.mark.parametrize(
    "lat,lon,expected_h,expected_v",
    [
        (28.65, 77.10, 24, 6),   # Delhi
        (19.10, 72.925, 24, 7),  # Mumbai
        (18.55, 73.875, 25, 7),  # Pune
    ],
)
def test_latlon_to_modis_tile(lat, lon, expected_h, expected_v):
    h, v = latlon_to_modis_tile(lat, lon)
    assert h == expected_h
    assert v == expected_v
