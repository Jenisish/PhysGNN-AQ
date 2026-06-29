"""Tests for VIIRS nighttime-lights helper (rasterio is optional)."""

from __future__ import annotations

import pandas as pd
import pytest


def test_viirs_import_error_without_rasterio(monkeypatch):
    """If rasterio is missing, the module should raise ImportError at use time."""
    import src.viirs as viirs_mod

    monkeypatch.setattr(
        viirs_mod, "_maybe_rasterio", lambda: (_ for _ in ()).throw(ImportError("mock"))
    )
    points = pd.DataFrame({"lat": [28.6], "lon": [77.2]})
    with pytest.raises(ImportError):
        viirs_mod.viirs_radiance_at_points(points, "fake.tif")


def test_viirs_radiance_with_mocked_rasterio(monkeypatch):
    """VIIRS radiance can be sampled with a mocked rasterio."""
    import src.viirs as viirs_mod

    class FakeSrc:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeRasterio:
        def open(self, path):
            return FakeSrc()

    def fake_sample_gen(src, coords):
        return [[5.0], [None], [-1.0]]

    fake = FakeRasterio()
    monkeypatch.setattr(viirs_mod, "_maybe_rasterio", lambda: (fake, fake_sample_gen))

    points = pd.DataFrame({"lat": [28.6, 28.7, 28.8], "lon": [77.2, 77.3, 77.4]})
    out = viirs_mod.viirs_radiance_at_points(points, "fake.tif")
    assert out["nightlight"].tolist() == [5.0, 0.0, 0.0]
