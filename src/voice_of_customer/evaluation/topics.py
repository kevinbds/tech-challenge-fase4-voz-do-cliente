"""Compara formas de marcar temas nos mesmos 400 comentários: 200 de ajuste e 200 de teste."""

import json

import numpy as np
import pandas as pd

from voice_of_customer import paths
from voice_of_customer.evaluation.metrics import interval
from voice_of_customer.topics.taxonomy import TOPICS

CODES = list(TOPICS)
# Uma expressão por ideia. Foram escritas antes de ver qualquer resultado no teste.
_NOT = r"n[aã]o (?:\w+ )?"
KEYWORDS = {
    "not_received": [_NOT + r"(?:receb|cheg|foi entreg|veio)", r"ainda n[aã]o", r"aguardando"],
    "late_delivery": [r"atras", r"demor", r"fora do prazo", r"passou do prazo"],
    "incomplete_order": [r"falt(?:ou|a|ando)", r"incomplet", r"s[oó] (?:receb|veio|cheg)"],
    "wrong_item": [r"errad", r"diferente", r"trocad", r"outr[oa] (?:cor|produto|modelo)"],
    "defect_or_quality": [
        r"defeit|quebrad|rasgad|amassad|danificad|arranhad|fr[aá]gil",
        r"n[aã]o funciona",
        r"(?:p[eé]ssim|m)[oaá]+ qualidade",
        r"qualidade (?:ruim|baixa)",
    ],
    "service_or_refund": [
        r"reembolso|estorn|devol|cancel|troca|dinheiro de volta",
        r"n[aã]o respond|sem resposta|contato|descaso",
    ],
    "praise_delivery": [r"r[aá]pid", r"(?:antes do|no|dentro do) (?:prazo|previsto)", r"pontual"],
    "praise_product": [
        r"(?:produto|qualidade) (?:\w+ )?(?:bo[ma]|[oó]tim|excelente|lind|maravilh|perfeit)",
        r"(?:bo[ma]|[oó]tim[oa]|excelente) (?:produto|qualidade)",
        r"lind[oa]|ador(?:ei|o)|amei|gostei",
    ],
    "praise_store": [
        r"recomend|parab[eé]ns|satisfeit|confi[aá]vel",
        r"(?:bom|[oó]timo) atendimento",
        r"^\W*(?:muito )?(?:bom|[oó]tim[oa]|excelente|tudo (?:certo|ok|bem))\W*$",
    ],
}


def to_flags(topics: pd.Series) -> np.ndarray:
    return np.array([[code in row for code in CODES] for row in topics])


def _with_other(flags: np.ndarray) -> np.ndarray:
    """Sem nenhum tema, marca "other"."""
    flags = flags.copy()
    flags[:, -1] = ~flags[:, :-1].any(axis=1)
    return flags


def by_keywords(texts: pd.Series) -> np.ndarray:
    lower = texts.str.lower()
    columns = [lower.str.contains("|".join(KEYWORDS[code])) for code in CODES[:-1]]
    return _with_other(np.column_stack([*columns, np.zeros(len(texts), bool)]))


def by_clusters(
    vectors: np.ndarray, train: np.ndarray, flags: np.ndarray, test: np.ndarray, clusters: int = 60
) -> np.ndarray:
    """Agrupa todos os comentários. Cada grupo recebe os temas comuns nos exemplos dele."""
    from sklearn.cluster import KMeans

    groups = KMeans(clusters, n_init=3, random_state=42).fit_predict(vectors)
    result = np.zeros((len(test), len(CODES)), bool)
    for i, group in enumerate(groups[test]):
        inside = flags[groups[train] == group]
        if len(inside):
            result[i] = inside.mean(axis=0) >= 0.5
    return _with_other(result)


def by_classifier(
    vectors: np.ndarray, train: np.ndarray, flags: np.ndarray, test: np.ndarray
) -> np.ndarray:
    """Regressão logística sobre os embeddings, treinada nos comentários de ajuste."""
    from sklearn.linear_model import LogisticRegression

    columns = [
        LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=1000)
        .fit(vectors[train], flags[:, i])
        .predict(vectors[test])
        for i in range(len(CODES) - 1)
    ]
    return _with_other(np.column_stack([*columns, np.zeros(len(test), bool)]))


def _score_group(score: int) -> str:
    """Os grupos de nota usados no sorteio da amostra."""
    return "low" if score <= 2 else "middle" if score == 3 else "high"


def f1_scores(expected: np.ndarray, found: np.ndarray) -> np.ndarray:
    hits = (expected & found).sum(axis=0)
    total = expected.sum(axis=0) + found.sum(axis=0)
    return np.divide(2 * hits, total, out=np.ones(len(total)), where=total > 0)


def measure(expected: np.ndarray, found: np.ndarray, rounds: int = 2000) -> dict:
    """F1 médio dos nove temas, com intervalo, e a parte dos comentários com tudo igual."""
    draws = np.random.default_rng(42).integers(len(expected), size=(rounds, len(expected)))
    macro = [f1_scores(expected[d], found[d])[:-1].mean() for d in draws]
    low, high = np.percentile(macro, [2.5, 97.5])
    f1 = f1_scores(expected, found)[:-1].mean()
    return {
        "f1": {"mean": round(f1, 3), "low": round(low, 3), "high": round(high, 3)},
        "all_equal": interval((expected == found).all(axis=1)),
    }


def by_topic(
    gold: pd.DataFrame, expected: np.ndarray, found: np.ndarray, scores: pd.Series
) -> list[dict]:
    """Precisão, recall e a frequência estimada, com cada nota no peso que tem nos comentários."""
    group = gold["score"].map(_score_group)
    size = scores.map(_score_group).value_counts()
    weight = group.map(size) / group.groupby(group).transform("size")
    weight = (weight / weight.sum()).to_numpy()
    rows = []
    for i, code in enumerate(CODES):
        hits = int((expected[:, i] & found[:, i]).sum())
        rows.append(
            {
                "topic": code,
                "examples": int(expected[:, i].sum()),
                "precision": round(hits / max(1, found[:, i].sum()), 3),
                "recall": round(hits / max(1, expected[:, i].sum()), 3),
                "gold_share": round(float(weight @ expected[:, i]), 3),
                "model_share": round(float(weight @ found[:, i]), 3),
            }
        )
    return rows


def evaluate_topics(
    documents: pd.DataFrame, vectors: np.ndarray, labels: dict[str, list[str]]
) -> dict:
    """ "vectors" traz um vetor por comentário, na mesma ordem de "documents"."""
    gold = pd.DataFrame(json.loads(paths.TOPICS_GOLD.read_text(encoding="utf-8")))
    position = {id_: i for i, id_ in enumerate(documents["id"])}
    gold["position"] = gold["id"].map(position)
    dev, test = (gold[gold["split"] == s].reset_index(drop=True) for s in ("dev", "test"))
    train, target = dev["position"].to_numpy(), test["position"].to_numpy()
    flags, expected = to_flags(dev["topics"]), to_flags(test["topics"])
    texts = documents["text"].iloc[target]
    llm = to_flags(documents["duplicate_key"].iloc[target].map(labels))
    methods = {
        "keywords": by_keywords(texts),
        "clusters": by_clusters(vectors, train, flags, target),
        "classifier": by_classifier(vectors, train, flags, target),
        "llm": llm,
    }
    return {
        "test_size": len(test),
        "methods": {name: measure(expected, found) for name, found in methods.items()},
        "llm_by_topic": by_topic(test, expected, llm, documents["score"]),
    }
