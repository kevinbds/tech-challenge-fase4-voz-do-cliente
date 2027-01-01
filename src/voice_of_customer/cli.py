import argparse
import json
from pathlib import Path

from voice_of_customer import paths


def _download(args: argparse.Namespace) -> None:
    from voice_of_customer.knowledge_base.download import download

    download(paths.SOURCES, paths.RAW, args.archive)
    print(f"Base conferida em {paths.RAW}")


def _prepare(_: argparse.Namespace) -> None:
    from voice_of_customer.knowledge_base.prepare import prepare

    reviews, documents, report = prepare(paths.RAW)
    reviews.drop(columns="text").to_parquet(paths.REVIEWS, index=False)
    documents.to_parquet(paths.DOCUMENTS, index=False)
    paths.KNOWLEDGE_BASE_REPORT.parent.mkdir(exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    paths.KNOWLEDGE_BASE_REPORT.write_text(text + "\n", encoding="utf-8")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="voc", description="Voz do cliente nas avaliações da Olist"
    )
    commands = parser.add_subparsers(required=True)
    download = commands.add_parser("download", help="baixa a base e confere os arquivos")
    download.add_argument("--archive", type=Path, help="usa um zip já baixado do Kaggle")
    download.set_defaults(func=_download)
    prepare = commands.add_parser("prepare", help="gera os documentos a partir da base")
    prepare.set_defaults(func=_prepare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
