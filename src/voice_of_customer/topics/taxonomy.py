"""Temas usados para contar do que os clientes falam."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    label: str
    description: str
    complaint: bool = True


TOPICS = {
    "not_received": Topic(
        "Não recebido", "o produto ainda não chegou, não foi entregue ou se perdeu"
    ),
    "late_delivery": Topic(
        "Atraso ou demora", "o prazo venceu, a entrega atrasou ou demorou demais"
    ),
    "incomplete_order": Topic(
        "Pedido incompleto", "chegou só parte do pedido, ou faltou item, peça ou acessório"
    ),
    "wrong_item": Topic(
        "Errado ou diferente do anunciado",
        "veio outro produto, ou cor, tamanho, modelo ou marca diferente do pedido ou da foto",
    ),
    "defect_or_quality": Topic(
        "Defeito, avaria ou baixa qualidade",
        "veio quebrado, com defeito, sujo ou mal embalado, não funciona, ou é de má qualidade",
    ),
    "service_or_refund": Topic(
        "Atendimento, troca ou reembolso",
        "a loja não responde ou não informa, ou o cliente pede troca, cancelamento ou reembolso",
    ),
    "praise_delivery": Topic(
        "Elogio à entrega", "a entrega foi rápida, no prazo ou antes do prazo", False
    ),
    "praise_product": Topic(
        "Elogio ao produto", "o cliente gostou do produto em si: bonito, bom, de qualidade", False
    ),
    "praise_store": Topic(
        "Elogio à loja ou geral",
        "recomenda, elogia a loja ou o atendimento, ou elogia sem dizer o quê",
        False,
    ),
    "other": Topic("Outro", "nenhum dos temas acima aparece no texto", False),
}
