"""Baixa a base da Olist e confere cada arquivo antes de usá-lo."""

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def missing_files(target: Path, files: dict[str, str]) -> list[str]:
    """Nomes dos arquivos ausentes ou diferentes da versão registrada."""
    return [
        name
        for name, expected in files.items()
        if not (target / name).is_file() or sha256(target / name) != expected
    ]


def extract(archive: Path, target: Path, files: dict[str, str]) -> None:
    """Extrai só as tabelas usadas pelo projeto e recusa conteúdo diferente do registrado."""
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zip_, tempfile.TemporaryDirectory(dir=target) as folder:
        for name, expected in files.items():
            partial = Path(folder) / name
            with zip_.open(name) as source, partial.open("wb") as output:
                shutil.copyfileobj(source, output)
            if sha256(partial) != expected:
                raise ValueError(
                    f"{name} não corresponde à versão registrada em config/sources.json"
                )
            partial.replace(target / name)


def download(sources: Path, target: Path, archive: Path | None = None) -> None:
    config = json.loads(sources.read_text(encoding="utf-8"))
    if not missing_files(target, config["files"]):
        return
    if archive:
        extract(archive, target, config["files"])
        return
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "olist.zip"
        with (
            urllib.request.urlopen(config["url"], timeout=60) as source,
            archive.open("wb") as output,
        ):
            shutil.copyfileobj(source, output)
        extract(archive, target, config["files"])
