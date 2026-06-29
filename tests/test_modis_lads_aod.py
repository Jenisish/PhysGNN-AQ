"""Tests for the free NASA LAADS MODIS MCD19A2 AOD ingestion module."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.modis_lads_aod import _list_lads_files, latlon_to_modis_tile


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


def test_list_lads_files_parses_json_content():
    fake_json = {
        "content": [
            {"name": "MCD19A2.A2024001.h24v06.061.2024001000000.hdf", "size": 1_000_000},
            {"name": "MCD19A2.A2024001.h24v07.061.2024001000000.hdf", "size": 1_000_000},
            {"name": "README.txt", "size": 100},
        ]
    }

    with patch("src.modis_lads_aod.requests.Session.get") as mock_get:
        mock_get.return_value.raise_for_status = lambda: None
        mock_get.return_value.json = lambda: fake_json
        files = _list_lads_files(2024, 1, 24, 6, token="fake-token")

    assert files == ["MCD19A2.A2024001.h24v06.061.2024001000000.hdf"]
