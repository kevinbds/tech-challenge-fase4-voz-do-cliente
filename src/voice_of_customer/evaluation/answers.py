"""Mede as respostas: leitura da pergunta, recusas e sustentação de cada frase."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

from voice_of_customer.assistant.answer import Answer, Assistant
from voice_of_customer.evaluation.metrics import interval, proportion
from voice_of_customer.evaluation.questions import EvaluationQuestion
from voice_of_customer.filters import NO_FILTERS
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
    return model.ask_json(instructions, text, _GRADE, 20)["grade"]


def to_record(question: EvaluationQuestion, answer: Answer) -> dict:
    """Guarda só os códigos dos comentários: o texto deles não vai para o repositório."""
    return {
        "id": question.id,
        "split": question.split,
        "kind": question.kind,
        "question": question.text,
        "plan_kind": answer.plan.kind,
        "has_filters": question.filters != NO_FILTERS,
        "filters_ok": answer.plan.filters == question.filters,
        "refusal": answer.refusal,
        "statements": [
            {"count": s.count, "text": s.text, "evidence": list(s.evidence)}
            for s in answer.statements
        ],
        "evidence": answer.evidence["id"].tolist() if len(answer.evidence) else [],
    }


def run(questions: list[EvaluationQuestion], assistant: Assistant) -> list[dict]:
    with ThreadPoolExecutor(4) as pool:
        answers = pool.map(lambda q: assistant.ask(q.text), questions)
        return [to_record(q, a) for q, a in zip(questions, answers, strict=True)]


def grade_answers(records: list[dict], texts: dict[str, str], model: ChatModel) -> Iterator[str]:
    """Acrescenta "support" a cada frase escrita pelo modelo e "useful" a cada resposta.

    A contagem fica fora de "support": o número vem do código, não dos exemplos.
    """
    for record in records:
        if record["refusal"]:
            continue
        for statement in record["statements"]:
            if statement["text"]:
                cited = [texts[record["evidence"][n - 1]] for n in statement["evidence"]]
                comments = "\n".join(f"- {text}" for text in cited)
                text = f"Comentários:\n{comments}\n\nFrase: {statement['text']}"
                statement["support"] = _grade(SUPPORT, text, model)
        answer = " ".join(f"{s['count']} {s['text']}" for s in record["statements"])
        text = f"Pergunta: {record['question']}\n\nResposta: {answer}"
        record["useful"] = _grade(USEFUL, text, model)
        yield record["id"]


def refusal_summary(records: list[dict]) -> dict:
    """Recusas certas, por tipo de pergunta sem base, e recusas por engano nas outras."""

    def refused(kinds: tuple[str, ...]) -> dict:
        return proportion([r["refusal"] is not None for r in records if r["kind"] in kinds])

    return {
        "refused_no_evidence": refused(("no_evidence",)),
        "refused_out_of_scope": refused(("out_of_scope",)),
        "refused_by_mistake": refused(ANSWERABLE),
    }


def summarize(records: list[dict]) -> dict:
    """A sustentação considera toda resposta dada, inclusive a perguntas que pediam recusa."""
    readable = [r for r in records if r["kind"] in ANSWERABLE]
    answered = [r for r in readable if not r["refusal"]]
    support = [[s["support"] for s in r["statements"] if "support" in s] for r in records]
    support = [grades for grades in support if grades]
    return {
        "questions": len(records),
        "kind_ok": proportion([r["plan_kind"] == r["kind"] for r in readable]),
        "filters_ok": proportion([r["filters_ok"] for r in readable if r["has_filters"]]),
        "filters_invented": proportion(
            [not r["filters_ok"] for r in readable if not r["has_filters"]]
        ),
        **refusal_summary(records),
        "statements": sum(map(len, support)),
        "fully_supported": interval(
            [sum(g == 2 for g in grades) for grades in support], [len(g) for g in support]
        ),
        "unsupported": sum(g == 0 for grades in support for g in grades),
        "useful": proportion([r["useful"] == 2 for r in answered]),
    }
