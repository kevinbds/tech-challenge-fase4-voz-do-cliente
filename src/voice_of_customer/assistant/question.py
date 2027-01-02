"""Entende a pergunta: que tipo de resposta ela pede e quais filtros cita."""

import json
from dataclasses import dataclass
from datetime import date

from voice_of_customer.filters import NO_FILTERS, Filters
from voice_of_customer.llm import ChatModel
from voice_of_customer.topics.taxonomy import TOPICS

KINDS = ("reports", "frequency", "out_of_scope")
DELIVERY = ("on_time", "late", "not_delivered")
STATES = "AC AL AM AP BA CE DF ES GO MA MG MS MT PA PB PE PI PR RJ RN RO RR RS SC SE SP TO".split()
INSTRUCTIONS = """Você prepara perguntas de gestores para uma busca em comentários de clientes
de uma loja online brasileira, escritos entre 2016 e 2018. Devolva JSON.

"kind":
- "frequency": pergunta pelo que é mais comum, pelos principais problemas ou elogios, por padrões,
  temas ou por quantos clientes dizem algo.
- "reports": pergunta o que os clientes contam sobre um assunto específico, ou pede exemplos.
- "out_of_scope": comentários de clientes não respondem. Exemplos: lucro, faturamento, estoque,
  previsão do futuro, concorrentes, conhecimento geral, pedido para escrever código ou texto.
Dúvida sobre um assunto que um cliente poderia comentar é "reports", mesmo que pareça raro.

"search": a pergunta reescrita em poucas palavras, do jeito que um cliente escreveria o comentário.

"focus": "complaints" se a pergunta quer problemas ou reclamações, "praise" se quer elogios ou o que
agrada, "all" se quer os dois ou não diz.

"topics": só para "frequency". Os temas a que a pergunta se limita. Lista vazia quando ela não cita
um assunto específico. Temas: {topics}

Filtros. Preencha só o que a pergunta diz, e deixe vazio o resto:
- "scores": notas de 1 a 5. Nota baixa ou cliente insatisfeito: [1, 2]. Nota alta ou cliente
  satisfeito: [4, 5].
- "delivery_status": "late" para pedidos que chegaram atrasados, "on_time" para os que chegaram no
  prazo, "not_delivered" para os sem entrega registrada. Use só quando a pergunta separa os pedidos
  por isso. Perguntar sobre atraso não é filtro.
- "categories": só quando a pergunta fala de um tipo de produto que corresponde a uma categoria.
- "states": siglas dos estados citados.
- "from" e "to": datas da compra, no formato AAAA-MM-DD."""


@dataclass(frozen=True)
class QuestionPlan:
    kind: str
    search: str
    focus: str = "all"
    topics: tuple[str, ...] = ()
    filters: Filters = NO_FILTERS


def _schema(categories: list[str]) -> dict:
    def many(values, kind="string"):
        return {"type": "array", "items": {"type": kind, "enum": list(values)}}

    fields = {
        "kind": {"type": "string", "enum": list(KINDS)},
        "search": {"type": "string"},
        "focus": {"type": "string", "enum": ["complaints", "praise", "all"]},
        "topics": many(TOPICS),
        "scores": many(range(1, 6), "integer"),
        "delivery_status": many(DELIVERY),
        "categories": many(categories),
        "states": many(STATES),
        "from": {"type": "string"},
        "to": {"type": "string"},
    }
    return {"type": "object", "properties": fields, "required": list(fields)}


def _date(text: str) -> date | None:
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _unique(values: list, allowed) -> tuple:
    """Mantém só valores permitidos. Marcar todos equivale a não filtrar."""
    found = tuple(v for v in allowed if v in values)
    return () if len(found) == len(tuple(allowed)) else found


def plan_question(question: str, categories: list[str], model: ChatModel) -> QuestionPlan:
    topics = "; ".join(f'"{code}" ({topic.label})' for code, topic in TOPICS.items())
    answer = json.loads(
        model.ask(INSTRUCTIONS.format(topics=topics), question, _schema(categories), 400)
    )
    filters = Filters(
        scores=_unique(answer["scores"], range(1, 6)),
        delivery_status=_unique(answer["delivery_status"], DELIVERY),
        categories=_unique(answer["categories"], categories),
        states=_unique(answer["states"], STATES),
        purchased_from=_date(answer["from"]),
        purchased_to=_date(answer["to"]),
    )
    return QuestionPlan(
        kind=answer["kind"],
        search=answer["search"].strip() or question,
        focus=answer["focus"],
        topics=_unique(answer["topics"], TOPICS) if answer["kind"] == "frequency" else (),
        filters=filters,
    )
