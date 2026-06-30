from __future__ import annotations

import json

from scripts.generate_manifest import sha256


def test_sha256_is_deterministic(tmp_path):
    p = tmp_path / "hello.txt"
    p.write_text("hello")
    h1 = sha256(p)
    h2 = sha256(p)
    assert isinstance(h1, str)
    assert len(h1) == 64
    assert h1 == h2


def test_manifest_generated(tmp_path):
    import scripts.generate_manifest as gm
    gm.ROOT = tmp_path
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "reports" / "gates").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "a.parquet").write_text("a")
    (tmp_path / "reports" / "gates" / "gate.json").write_text('{"x": 1}')
    gm.main()
    manifest_path = tmp_path / "reports" / "reproducibility_manifest.json"
    assert manifest_path.exists()
    data = json.loads(manifest_path.read_text())
    assert data["n_files"] == 2
