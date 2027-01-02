"""Mede as respostas: leitura da pergunta, recusas e sustentação de cada frase."""

import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

from voice_of_customer.assistant.answer import Answer, Assistant
from voice_of_customer.evaluation.metrics import interval
from voice_of_customer.evaluation.questions import EvaluationQuestion
from voice_of_customer.llm import ChatModel

ANSWERABLE = ("reports", "frequency")
SUPPORT = """Você confere se uma frase é sustentada por comentários de clientes. Dê uma nota:

2: os comentários dizem tudo o que a frase afirma.
1: os comentários dizem parte do que a frase afirma, ou a frase exagera.
0: os comentários não dizem o que a frase afirma, ou dizem o contrário.

Use só os comentários. Não use o que você sabe de outro lugar."""
USEFUL = """Você avalia a resposta que um gestor de loja online recebeu. Dê uma nota:

2: responde ao que foi perguntado.
1: responde só a uma parte, ou foge um pouco do assunto.
0: não responde ao que foi perguntado.

Avalie só se a resposta trata da pergunta. A veracidade é conferida em outro lugar."""
_GRADE = {
    "type": "object",
    "properties": {"grade": {"type": "integer", "enum": [0, 1, 2]}},
    "required": ["grade"],
}


def _grade(instructions: str, text: str, model: ChatModel) -> int:
    return json.loads(model.ask(instructions, text, _GRADE, 20))["grade"]


def to_record(question: EvaluationQuestion, answer: Answer) -> dict:
    """Guarda só os códigos dos comentários: o texto deles não vai para o repositório."""
    return {
        "id": question.id,
        "split": question.split,
        "kind": question.kind,
        "question": question.text,
        "plan_kind": answer.plan.kind,
        "filters_ok": answer.plan.filters == question.filters,
        "refusal": answer.refusal,
        "statements": [{"text": s.text, "evidence": list(s.evidence)} for s in answer.statements],
        "evidence": answer.evidence["id"].tolist() if len(answer.evidence) else [],
    }


def run(questions: list[EvaluationQuestion], assistant: Assistant) -> list[dict]:
    with ThreadPoolExecutor(4) as pool:
        answers = pool.map(lambda q: assistant.ask(q.text), questions)
        return [to_record(q, a) for q, a in zip(questions, answers, strict=True)]


def grade_answers(records: list[dict], texts: dict[str, str], model: ChatModel) -> Iterator[str]:
    """Acrescenta "support" a cada frase escrita pelo modelo e "useful" a cada resposta.

    As frases de contagem ficam fora de "support": o número vem do código, não dos exemplos.
    """
    for record in records:
        if record["refusal"]:
            continue
        for statement in record["statements"]:
            if not is_count(statement["text"]):
                cited = [texts[record["evidence"][n - 1]] for n in statement["evidence"]]
                comments = "\n".join(f"- {text}" for text in cited)
                text = f"Comentários:\n{comments}\n\nFrase: {statement['text']}"
                statement["support"] = _grade(SUPPORT, text, model)
        answer = " ".join(s["text"] for s in record["statements"])
        text = f"Pergunta: {record['question']}\n\nResposta: {answer}"
        record["useful"] = _grade(USEFUL, text, model)
        yield record["id"]


def is_count(text: str) -> bool:
    return "% dos comentários (" in text


def refusal_summary(records: list[dict]) -> dict:
    """Recusas certas entre as perguntas sem base e recusas por engano entre as outras."""
    refused = {True: [], False: []}
    for record in records:
        refused[record["kind"] in ANSWERABLE].append(record["refusal"] is not None)
    return {
        "correct_refusals": f"{sum(refused[False])}/{len(refused[False])}",
        "wrong_refusals": f"{sum(refused[True])}/{len(refused[True])}",
    }


def summarize(records: list[dict]) -> dict:
    answered = [r for r in records if r["kind"] in ANSWERABLE and not r["refusal"]]
    readable = [r for r in records if r["kind"] in ANSWERABLE]
    support = [s["support"] for r in answered for s in r["statements"] if "support" in s]
    return {
        "questions": len(records),
        "kind_ok": interval([r["plan_kind"] == r["kind"] for r in readable]),
        "filters_ok": interval([r["filters_ok"] for r in readable]),
        **refusal_summary(records),
        "statements": len(support),
        "fully_supported": interval([s == 2 for s in support]),
        "unsupported": sum(s == 0 for s in support),
        "useful": interval([r["useful"] == 2 for r in answered]),
    }
