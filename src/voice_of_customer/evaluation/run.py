"""Roda cada avaliação e grava o resultado em reports/."""

import json
import time
from pathlib import Path

import pandas as pd

from voice_of_customer import paths
from voice_of_customer.evaluation import answers, retrieval, topics
from voice_of_customer.evaluation.questions import load_questions
from voice_of_customer.formatting import describe_filters
from voice_of_customer.llm import ChatModel
from voice_of_customer.models import encoder, reranker
from voice_of_customer.retrieval.lexical import LexicalSearch
from voice_of_customer.retrieval.vector import VectorSearch

LIMITS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3)


def save(name: str, content: dict) -> None:
    path: Path = paths.REPORTS / f"{name}.json"
    text = json.dumps(content, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"Resultado gravado em {path.relative_to(paths.ROOT)}")


def run_topics() -> None:
    from voice_of_customer.topics.labeling import read_labels

    documents = pd.read_parquet(paths.DOCUMENTS)
    vectors = VectorSearch(documents, paths.INDEXES, "bge-m3", encoder("bge-m3")).vectors()
    save("topics", topics.evaluate_topics(documents, vectors, read_labels(paths.TOPIC_LABELS)))


def run_search() -> None:
    from voice_of_customer.assistant.question import plan_question

    documents = pd.read_parquet(paths.DOCUMENTS)
    categories = sorted(documents["category"].unique())
    questions = [q for q in load_questions() if q.kind == "reports" and q.split != "final"]
    rewrites = {q.id: plan_question(q.text, categories, ChatModel()).search for q in questions}
    vectors = {
        name: VectorSearch(documents, paths.INDEXES, name, encoder(name))
        for name in ("minilm", "bge-m3")
    }
    engines = retrieval.engines(documents, LexicalSearch(documents), vectors, reranker(), rewrites)
    results = {name: {q.id: find(q) for q in questions} for name, find in engines.items()}
    pool = {q.id: sorted(set().union(*[r[q.id] for r in results.values()])) for q in questions}
    for q in questions:  # comentário fora do filtro pedido já vale zero, sem precisar de nota
        allowed = q.filters.mask(documents)
        pool[q.id] = [p for p in pool[q.id] if allowed.iat[p]]
    judgments = retrieval.read_judgments(paths.JUDGMENTS)
    judge = ChatModel(model=retrieval.JUDGE)
    judged = 0
    for q in questions:  # grava a cada pergunta, para continuar de onde parou
        judged += sum(retrieval.judge_missing([q], pool, documents, judgments, judge))
        retrieval.write_judgments(paths.JUDGMENTS, judgments)
    print(f"{judged} pares avaliados agora, {len(judgments)} no total")
    scores = retrieval.score(questions, results, documents, judgments)
    filtered = scores[scores["filtered"] & (scores["split"] == "test")]
    save(
        "search",
        {
            "k": retrieval.K,
            "judge": retrieval.JUDGE,
            "pairs": len(judgments),
            "judge_check": retrieval.agreement(
                retrieval.read_judgments(paths.JUDGMENTS_CHECK), judgments
            ),
            "dev": retrieval.summarize(scores[scores["split"] == "dev"]),
            "test": retrieval.summarize(scores[scores["split"] == "test"]),
            "test_with_filters": retrieval.summarize(filtered),
            "inside_filters": filtered.groupby("engine", sort=False)["inside_filters"]
            .mean()
            .round(3)
            .to_dict(),
            "rewrites": rewrites,
        },
    )


def run_limits() -> None:
    """Testa limites de relevância só nas perguntas de ajuste, para escolher o de recusa."""
    from voice_of_customer.assistant.load import load_assistant

    assistant = load_assistant()
    questions = [q for q in load_questions() if q.split == "dev" and q.kind != "frequency"]

    def measure() -> dict:
        records = answers.run(questions, assistant)
        wrong = [r for r in records if (r["refusal"] is None) != (r["kind"] in answers.ANSWERABLE)]
        return answers.refusal_summary(records) | {"mistakes": [r["id"] for r in wrong]}

    chosen = assistant.min_relevance
    results = {}
    for limit in LIMITS:
        assistant.min_relevance = limit
        results[str(limit)] = measure()
        print(limit, results[str(limit)], flush=True)
    assistant.use_rewrite = False
    without = {}
    for limit in (0.0, chosen):
        assistant.min_relevance = limit
        without[str(limit)] = measure()
        print("sem reescrita", limit, without[str(limit)], flush=True)
    save(
        "limits", {"split": "dev", "chosen": chosen, "limits": results, "without_rewrite": without}
    )


def run_answers() -> None:
    from voice_of_customer.assistant.load import load_assistant

    assistant = load_assistant()
    texts = assistant.documents.set_index("id")["text"].to_dict()
    records = answers.run(load_questions(), assistant)
    for done, _ in enumerate(
        answers.grade_answers(records, texts, ChatModel(model=retrieval.JUDGE)), 1
    ):
        if done % 20 == 0:
            print(f"{done} respostas avaliadas", flush=True)
    splits = dict.fromkeys(r["split"] for r in records)
    summary = {s: answers.summarize([r for r in records if r["split"] == s]) for s in splits}
    save("answers", {"judge": retrieval.JUDGE, "summary": summary, "answers": records})


def run_challenge() -> None:
    """Responde às perguntas citadas no enunciado, uma por vez, e marca o tempo de cada uma."""
    from voice_of_customer.assistant.load import load_assistant

    assistant = load_assistant()
    questions = json.loads(paths.CHALLENGE_QUESTIONS.read_text(encoding="utf-8"))
    assistant.ask(questions[0])  # a primeira carrega os modelos e ficaria fora da média
    records = []
    for question in questions:
        start = time.perf_counter()
        answer = assistant.ask(question)
        seconds = round(time.perf_counter() - start, 1)
        records.append(
            {
                "question": question,
                "kind": answer.plan.kind,
                "filters": describe_filters(answer.plan.filters),
                "seconds": seconds,
                "answer": answer.text,
                "evidence": answer.evidence["id"].tolist() if len(answer.evidence) else [],
            }
        )
    times = sorted(r["seconds"] for r in records)
    save("challenge", {"median_seconds": times[len(times) // 2], "answers": records})


def run_hard() -> None:
    """Perguntas que a contagem de temas não sabe responder: o sistema recusa ou avisa?

    Confere também se o aviso aparece à toa nas perguntas de contagem que ele sabe responder.
    """
    from voice_of_customer.assistant.load import load_assistant

    assistant = load_assistant()

    def reaction(question: str) -> dict:
        answer = assistant.ask(question)
        noticed = "refused" if answer.refusal else "warned" if answer.warning else "none"
        return {"question": question, "noticed": noticed, "answer": answer.text}

    hard = json.loads(paths.HARD_QUESTIONS.read_text(encoding="utf-8"))
    counting = [q.text for q in load_questions() if q.kind == "frequency"]
    groups = {"hard": [reaction(q) for q in hard], "counting": [reaction(q) for q in counting]}
    summary = {
        name: {"total": len(rows)}
        | {kind: sum(r["noticed"] == kind for r in rows) for kind in ("refused", "warned", "none")}
        for name, rows in groups.items()
    }
    print(summary)
    save("hard", {"summary": summary, **groups})


EVALUATIONS = {
    "topics": run_topics,
    "search": run_search,
    "limits": run_limits,
    "answers": run_answers,
    "challenge": run_challenge,
    "hard": run_hard,
}
