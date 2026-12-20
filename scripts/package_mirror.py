"""Build the text sample with its runtime, without model weights or session data."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]


def package(target: Path):
    paths = [
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "characters/mirror/pack.yaml",
        "characters/mirror/README.md",
        "characters/mirror/sample.py",
    ]
    paths.extend(str(p.relative_to(ROOT)) for p in (ROOT / "src/numen").rglob("*.py"))
    paths.extend(
        f"src/numen/inspector/{name}"
        for name in ("index.html", "dashboard.js", "dashboard.css")
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w") as archive:
        for path in sorted(paths):
            source = ROOT / path
            if source.is_symlink() or not source.resolve().is_relative_to(ROOT):
                raise ValueError(f"Unexpected sample path {path}")
            name = source.relative_to(ROOT).as_posix()
            data = source.read_bytes()
            archive.writestr(ZipInfo("numen-mirror/" + name), data, compress_type=ZIP_DEFLATED)
            if name == "characters/mirror/README.md":
                archive.writestr(
                    ZipInfo("numen-mirror/README.md"),
                    data.replace(b"](pack.yaml)", b"](characters/mirror/pack.yaml)").replace(
                        b"](sample.py)", b"](characters/mirror/sample.py)"
                    ),
                    compress_type=ZIP_DEFLATED,
                )


if __name__ == "__main__":
    output = ROOT / "dist/numen-mirror.zip"
    package(output)
    print(output)
