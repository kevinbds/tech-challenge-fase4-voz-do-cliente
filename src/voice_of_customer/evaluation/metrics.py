"""Medidas usadas nas comparações, com intervalo de incerteza."""

from math import log2

import numpy as np


def precision(grades: list[int], k: int) -> float:
    """Parte dos k primeiros que ajuda a responder. Vaga não preenchida conta como erro."""
    return sum(g > 0 for g in grades[:k]) / k


def recall(grades: list[int], all_grades: list[int], k: int) -> float:
    """Parte dos comentários que ajudam, entre todos os avaliados, que apareceu nos k primeiros."""
    known = sum(g > 0 for g in all_grades)
    return sum(g > 0 for g in grades[:k]) / known if known else 0.0


def ndcg(grades: list[int], all_grades: list[int], k: int) -> float:
    """Valoriza os melhores comentários no topo da lista. 1 é a ordem perfeita."""

    def gain(values):
        return sum((2**g - 1) / log2(i + 2) for i, g in enumerate(values[:k]))

    best = gain(sorted(all_grades, reverse=True))
    return gain(grades) / best if best else 0.0


def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de 95% para uma proporção. Serve também para poucos casos e para 0 ou 100%."""
    share = hits / total
    center = (share + z**2 / (2 * total)) / (1 + z**2 / total)
    margin = z * np.sqrt(share * (1 - share) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return round(max(0.0, float(center - margin)), 4), round(min(1.0, float(center + margin)), 4)


def proportion(values: list[bool]) -> dict:
    """Quantos acertos, de quantos casos, com o intervalo de 95%."""
    hits, total = sum(values), len(values)
    if not total:
        return {"hits": 0, "total": 0}
    low, high = wilson(hits, total)
    return {"hits": hits, "total": total, "low": low, "high": high}


def interval(values, sizes=None, rounds: int = 5000, seed: int = 42) -> dict[str, float]:
    """Média e intervalo de 95%, sorteando as perguntas com reposição.

    Com "sizes", cada pergunta traz um total de acertos e quantos itens tinha. Assim as frases de
    uma mesma resposta são sorteadas juntas, porque não são independentes.
    """
    values = np.asarray(values, float)
    sizes = np.ones(len(values)) if sizes is None else np.asarray(sizes, float)
    draws = np.random.default_rng(seed).integers(len(values), size=(rounds, len(values)))
    low, high = np.percentile(values[draws].sum(axis=1) / sizes[draws].sum(axis=1), [2.5, 97.5])
    mean = values.sum() / sizes.sum()
    return {"mean": round(mean, 3), "low": round(low, 3), "high": round(high, 3)}
