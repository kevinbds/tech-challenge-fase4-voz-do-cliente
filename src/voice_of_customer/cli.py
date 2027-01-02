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
    paths.KNOWLEDGE_BASE_REPORT.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def _index(args: argparse.Namespace) -> None:
    import pandas as pd

    from voice_of_customer.models import encoder
    from voice_of_customer.retrieval.vector import VectorSearch

    documents = pd.read_parquet(paths.DOCUMENTS)
    search = VectorSearch(documents, paths.INDEXES, args.model, encoder(args.model))
    added = search.index(documents)
    if len(search) != len(documents):
        raise SystemExit(f"Índice com {len(search)} itens para {len(documents)} documentos")
    print(f"Índice {args.model}: {len(search)} documentos, {added} novos")


def _label(args: argparse.Namespace) -> None:
    import pandas as pd

    from voice_of_customer.llm import ChatModel
    from voice_of_customer.topics import labeling

    documents = pd.read_parquet(paths.DOCUMENTS)
    if args.published:
        labels = labeling.published_labels(documents, paths.PUBLISHED_LABELS)
        labeling.write_labels(labels, paths.TOPIC_LABELS)
        print(f"{len(labels)} comentários com os temas publicados.")
        return
    documents = documents.drop_duplicates("duplicate_key")
    texts = documents.sample(frac=1, random_state=42).set_index("duplicate_key")["text"].to_dict()
    done = 0
    for size in labeling.label_all(texts, paths.TOPIC_LABELS, ChatModel()):
        done += size
        if done % 1000 < size:
            print(f"{done} comentários lidos agora, de {len(texts)} no total", flush=True)
    labels = labeling.read_labels(paths.TOPIC_LABELS)
    missing = len(texts.keys() - labels.keys())
    if missing:
        raise SystemExit(f"Faltam {missing} comentários. Rode de novo.")
    labeling.publish_labels(documents, labels, paths.PUBLISHED_LABELS)
    print("Todos têm tema.")


def _evaluate(args: argparse.Namespace) -> None:
    from voice_of_customer.assistant.load import MissingStep
    from voice_of_customer.evaluation.run import EVALUATIONS

    try:
        EVALUATIONS[args.part]()
    except MissingStep as error:
        raise SystemExit(str(error)) from error


def _analyze(_: argparse.Namespace) -> None:
    import pandas as pd

    from voice_of_customer.evaluation.run import save
    from voice_of_customer.management import analyze
    from voice_of_customer.topics.frequency import add_topics
    from voice_of_customer.topics.labeling import read_labels

    documents = add_topics(pd.read_parquet(paths.DOCUMENTS), read_labels(paths.TOPIC_LABELS))
    save("management", analyze(documents, pd.read_parquet(paths.REVIEWS)))


def _app(_: argparse.Namespace) -> None:
    import subprocess
    import sys

    script = str(paths.ROOT / "src" / "voice_of_customer" / "app.py")
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", script]))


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
    index = commands.add_parser("index", help="gera os embeddings e o índice vetorial")
    index.add_argument("--model", choices=["bge-m3", "minilm"], default="bge-m3")
    index.set_defaults(func=_index)
    label = commands.add_parser("label", help="marca os temas de cada comentário")
    label.add_argument(
        "--published", action="store_true", help="usa os temas de reports/topic_labels.csv"
    )
    label.set_defaults(func=_label)
    evaluate = commands.add_parser("evaluate", help="mede os temas, a busca ou as respostas")
    evaluate.add_argument(
        "part", choices=["topics", "search", "limits", "answers", "challenge", "hard"]
    )
    evaluate.set_defaults(func=_evaluate)
    analyze = commands.add_parser("analyze", help="cruza os temas com a entrega e as categorias")
    analyze.set_defaults(func=_analyze)
    app = commands.add_parser("app", help="abre a tela do assistente")
    app.set_defaults(func=_app)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
