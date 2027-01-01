"""Parse official MedDRA ASCII files.

Fields are `$`-delimited. Quote characters that appear inside a term name are
kept as official wording; they are not treated as CSV quoting.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterator

REQUIRED_FILES = [
    "meddra_release.asc",
    "soc.asc",
    "hlgt.asc",
    "hlt.asc",
    "pt.asc",
    "llt.asc",
    "mdhier.asc",
    "soc_hlgt.asc",
    "hlgt_hlt.asc",
    "hlt_pt.asc",
    "meddra_history_english.asc",
    "smq_list.asc",
    "smq_content.asc",
    "intl_ord.asc",
]

EXPECTED_MIN_FIELDS = {
    "meddra_release.asc": 2,
    "soc.asc": 3,
    "hlgt.asc": 2,
    "hlt.asc": 2,
    "pt.asc": 4,
    "llt.asc": 10,
    "mdhier.asc": 12,
    "soc_hlgt.asc": 2,
    "hlgt_hlt.asc": 2,
    "hlt_pt.asc": 2,
    "meddra_history_english.asc": 6,
    "smq_list.asc": 9,
    "smq_content.asc": 9,
    "intl_ord.asc": 2,
}


class MedDRAParseError(ValueError):
    pass


def split_record(line: str) -> list[str]:
    return line.rstrip("\r\n").split("$")


def iter_records(path: Path) -> Iterator[list[str]]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    if not text:
        return
    # meddra_release.asc may lack a trailing newline.
    lines = text.splitlines() or [text]
    min_fields = EXPECTED_MIN_FIELDS.get(path.name, 1)
    for index, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        fields = split_record(line)
        if len(fields) < min_fields:
            raise MedDRAParseError(
                f"{path.name}:{index} has {len(fields)} fields; expected at least {min_fields}"
            )
        yield fields


def read_records(path: Path) -> list[list[str]]:
    return list(iter_records(path))


def _safe_extract_zip(zip_path: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            target = (dest / info.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise MedDRAParseError(f"Unsafe ZIP path: {info.filename}")
        archive.extractall(dest)
    # Prefer a directory that actually contains the ASCII files.
    if (dest / "meddra_release.asc").exists():
        return dest
    matches = list(dest.rglob("meddra_release.asc"))
    if not matches:
        raise MedDRAParseError("ZIP does not contain meddra_release.asc")
    return matches[0].parent


def resolve_source(source: Path, work_dir: Path) -> Path:
    source = source.expanduser().resolve()
    if source.is_file() and source.suffix.lower() == ".zip":
        return _safe_extract_zip(source, work_dir / "extracted")
    if source.is_dir():
        if (source / "meddra_release.asc").exists():
            return source
        nested = list(source.rglob("meddra_release.asc"))
        if nested:
            return nested[0].parent
    raise MedDRAParseError(f"MedDRA source not found: {source}")


def validate_source_files(directory: Path) -> None:
    missing = [name for name in REQUIRED_FILES if not (directory / name).exists()]
    if missing:
        raise MedDRAParseError(f"Missing MedDRA files: {', '.join(missing)}")
