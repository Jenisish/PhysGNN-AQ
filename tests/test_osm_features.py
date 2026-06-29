"""Tests for OSM feature helpers (osmnx is optional)."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock

import pandas as pd
import pytest


def test_osm_features_import_error_without_osmnx(monkeypatch):
    """If osmnx is missing, the module should raise ImportError at use time."""
    import src.osm_features as osm_mod

    monkeypatch.setattr(osm_mod, "_maybe_osmnx", lambda: (_ for _ in ()).throw(ImportError("mock")))
    points = pd.DataFrame({"lat": [28.6], "lon": [77.2]})
    with pytest.raises(ImportError):
        osm_mod.road_density_at_points(points)


def test_land_use_fractions_with_mocked_osmnx(monkeypatch):
    """Land-use fractions can be computed with a mocked osmnx."""
    import src.osm_features as osm_mod

    class FakeGDF:
        def __init__(self):
            self._data = {
                "landuse": ["residential", None, None],
                "leisure": [None, "park", None],
                "natural": [None, None, "water"],
            }

        def __getitem__(self, key):
            return pd.Series(self._data[key])

        def to_crs(self, *args, **kwargs):
            return self

        @property
        def area(self):
            return pd.Series([10000.0, 5000.0, 3000.0])

        @property
        def empty(self):
            return False

    fake_ox = MagicMock()
    fake_ox.features.features_from_bbox.return_value = FakeGDF()
    monkeypatch.setattr(osm_mod, "_maybe_osmnx", lambda: fake_ox)

    points = pd.DataFrame({"lat": [28.6], "lon": [77.2], "point_id": ["p1"]})
    out = osm_mod.land_use_fractions_at_points(points, buffer_meters=1000)
    assert "lulc_built" in out.columns
    assert "lulc_green" in out.columns
    assert "lulc_water" in out.columns
