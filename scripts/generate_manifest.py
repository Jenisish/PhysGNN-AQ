"""Generate a reproducibility manifest by hashing key data and report artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path("/Users/king/Documents/Researching")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files() -> list[Path]:
    files: list[Path] = []
    for ext in ("*.parquet", "*.csv"):
        files.extend((ROOT / "data" / "processed").glob(ext))
    for subdir in ("data/raw", "reports/gates", "reports/tables"):
        files.extend((ROOT / subdir).glob("**/*"))
    files = [p for p in files if p.is_file()]
    return sorted(files)


def main() -> None:
    files = collect_files()
    manifest = {
        "n_files": len(files),
        "files": {str(p.relative_to(ROOT)): sha256(p) for p in files},
    }
    out = ROOT / "reports" / "reproducibility_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"Wrote manifest with {len(files)} files to {out}")


if __name__ == "__main__":
    main()
