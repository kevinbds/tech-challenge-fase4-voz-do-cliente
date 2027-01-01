"""Baixa a base da Olist e confere cada arquivo antes de usá-lo."""

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path


def sha256(caminho: Path) -> str:
    with caminho.open("rb") as arquivo:
        return hashlib.file_digest(arquivo, "sha256").hexdigest()


def faltando(destino: Path, arquivos: dict[str, str]) -> list[str]:
    """Nomes dos arquivos ausentes ou diferentes da versão registrada."""
    return [
        nome
        for nome, esperado in arquivos.items()
        if not (destino / nome).is_file() or sha256(destino / nome) != esperado
    ]


def extrair(pacote: Path, destino: Path, arquivos: dict[str, str]) -> None:
    """Extrai só as tabelas usadas pelo projeto e recusa conteúdo diferente do registrado."""
    destino.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(pacote) as zip_, tempfile.TemporaryDirectory(dir=destino) as pasta:
        for nome, esperado in arquivos.items():
            provisorio = Path(pasta) / nome
            with zip_.open(nome) as origem, provisorio.open("wb") as saida:
                shutil.copyfileobj(origem, saida)
            if sha256(provisorio) != esperado:
                raise ValueError(
                    f"{nome} não corresponde à versão registrada em config/fontes.json"
                )
            provisorio.replace(destino / nome)


def baixar(fontes: Path, destino: Path, pacote: Path | None = None) -> None:
    config = json.loads(fontes.read_text(encoding="utf-8"))
    if not faltando(destino, config["arquivos"]):
        return
    if pacote:
        extrair(pacote, destino, config["arquivos"])
        return
    with tempfile.TemporaryDirectory() as pasta:
        pacote = Path(pasta) / "olist.zip"
        with (
            urllib.request.urlopen(config["url"], timeout=60) as origem,
            pacote.open("wb") as saida,
        ):
            shutil.copyfileobj(origem, saida)
        extrair(pacote, destino, config["arquivos"])
