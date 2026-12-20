"""Build the text sample with its runtime, without model weights or session data."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]


def package(target: Path, language="ru"):
    pack = "characters/mirror_en" if language == "en" else "characters/mirror"
    root = target.stem
    paths = [
        "LICENSE",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        f"{pack}/pack.yaml",
        f"{pack}/README.md",
        f"{pack}/sample.py",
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
            archive.writestr(ZipInfo(f"{root}/{name}"), data, compress_type=ZIP_DEFLATED)
            if name == f"{pack}/README.md":
                archive.writestr(
                    ZipInfo(f"{root}/README.md"),
                    data.replace(b"](pack.yaml)", f"]({pack}/pack.yaml)".encode()).replace(
                        b"](sample.py)", f"]({pack}/sample.py)".encode()
                    ),
                    compress_type=ZIP_DEFLATED,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=["en", "ru"], default="ru")
    language = parser.parse_args().language
    output = ROOT / "dist" / ("numen-mirror-en.zip" if language == "en" else "numen-mirror.zip")
    package(output, language)
    print(output)
