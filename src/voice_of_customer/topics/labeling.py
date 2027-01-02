"""Lê cada comentário com o modelo de linguagem e marca os temas que aparecem nele."""

import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from voice_of_customer.llm import ChatModel, InvalidAnswer
from voice_of_customer.topics.taxonomy import TOPICS

BATCH = 10
INSTRUCTIONS = """Você lê comentários de clientes de uma loja online e marca os temas de cada um.

Temas:
{topics}

Regras:
- Marque todos os temas que o texto diz com clareza, e só eles.
- Se o produto ainda não chegou, marque "not_received". Junte "late_delivery" só se o texto citar
  prazo vencido, atraso ou demora.
- "Chegou no prazo" ou "chegou antes" é "praise_delivery", mesmo que o resto seja reclamação.
- "Recomendo", sozinho ou junto de outro elogio, é "praise_store".
- Dizer que o produto chegou inteiro ou bem embalado não é "praise_product".
- Use "other" só quando nenhum outro tema servir, e nunca junto de outro."""


def instructions() -> str:
    lines = [f'- "{code}": {topic.description}' for code, topic in TOPICS.items()]
    return INSTRUCTIONS.format(topics="\n".join(lines))


def _schema(size: int) -> dict:
    keys = [str(i) for i in range(1, size + 1)]
    topics = {
        "type": "array",
        "items": {"type": "string", "enum": list(TOPICS)},
        "minItems": 1,
        "maxItems": 5,
    }
    return {"type": "object", "properties": dict.fromkeys(keys, topics), "required": keys}


def tidy(labels: list[str]) -> list[str]:
    """Tira repetidos, descarta "other" quando há outro tema e fixa a ordem da lista."""
    found = [code for code in TOPICS if code in labels]
    return [code for code in found if code != "other"] or ["other"]


def label_batch(texts: list[str], model: ChatModel) -> list[list[str]]:
    numbered = "\n".join(f"{i}. {text}" for i, text in enumerate(texts, 1))
    answer = model.ask_json(instructions(), numbered, _schema(len(texts)), 60 * len(texts))
    return [tidy(answer[str(i)]) for i in range(1, len(texts) + 1)]


def label_or_split(texts: list[str], model: ChatModel) -> list[list[str] | None]:
    """Se a resposta vier cortada, divide o lote. Um texto que falha sozinho fica sem tema."""
    try:
        return label_batch(texts, model)
    except InvalidAnswer:
        if len(texts) == 1:
            return [None]
        half = len(texts) // 2
        return label_or_split(texts[:half], model) + label_or_split(texts[half:], model)


def _complete_lines(path: Path) -> str:
    """Ignora a última linha se o computador desligou no meio da gravação."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return text[: text.rfind("\n") + 1]


def read_labels(path: Path) -> dict[str, list[str]]:
    rows = map(json.loads, _complete_lines(path).splitlines())
    return {row["key"]: row["topics"] for row in rows}


def write_labels(labels: dict[str, list[str]], path: Path) -> None:
    lines = [json.dumps({"key": k, "topics": v}, ensure_ascii=False) for k, v in labels.items()]
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n")


def publish_labels(documents: pd.DataFrame, labels: dict[str, list[str]], path: Path) -> None:
    """Grava os temas pelo código da avaliação. O texto do cliente não vai para o repositório."""
    first = documents.drop_duplicates("duplicate_key").sort_values("id")
    topics = [" ".join(labels[key]) for key in first["duplicate_key"]]
    table = pd.DataFrame({"id": first["id"], "topics": topics})
    table.to_csv(path, index=False, lineterminator="\n")


def published_labels(documents: pd.DataFrame, path: Path) -> dict[str, list[str]]:
    keys = documents.set_index("id")["duplicate_key"]
    table = pd.read_csv(path)
    return {
        keys[code]: topics.split()
        for code, topics in zip(table["id"], table["topics"], strict=True)
    }


def label_all(
    texts: dict[str, str], path: Path, model: ChatModel, workers: int = 4
) -> Iterator[int]:
    """Marca os textos que faltam e grava a cada lote, para poder continuar de onde parou."""
    done = read_labels(path)
    pending = [(key, text) for key, text in texts.items() if key not in done]
    batches = [pending[i : i + BATCH] for i in range(0, len(pending), BATCH)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_complete_lines(path), encoding="utf-8", newline="\n")
    pool = ThreadPoolExecutor(workers)
    try:
        jobs = {pool.submit(label_or_split, [t for _, t in b], model): b for b in batches}
        for job in as_completed(jobs):
            labeled = [
                (key, topics)
                for (key, _), topics in zip(jobs[job], job.result(), strict=True)
                if topics
            ]
            with path.open("a", encoding="utf-8", newline="\n") as file:
                for key, topics in labeled:
                    row = {"key": key, "topics": topics}
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            yield len(labeled)
    finally:
        pool.shutdown(cancel_futures=True)
