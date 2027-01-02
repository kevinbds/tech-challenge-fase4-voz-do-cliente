"""Textos mostrados às pessoas: números, categorias e situação da entrega."""

from voice_of_customer.filters import Filters

DELIVERY = {
    "on_time": "No prazo",
    "late": "Com atraso",
    "not_delivered": "Sem entrega registrada",
}
_ACCENTS = {
    "acessorios": "acessórios",
    "bebes": "bebês",
    "cafe": "café",
    "construcao": "construção",
    "decoracao": "decoração",
    "domesticas": "domésticas",
    "eletrodomesticos": "eletrodomésticos",
    "eletronicos": "eletrônicos",
    "eletroportateis": "eletroportáteis",
    "escritorio": "escritório",
    "iluminacao": "iluminação",
    "industria": "indústria",
    "informatica": "informática",
    "moveis": "móveis",
    "musica": "música",
    "relogios": "relógios",
    "saude": "saúde",
    "seguranca": "segurança",
    "sinalizacao": "sinalização",
    "tecnicos": "técnicos",
}


def percent(value: float, places: int = 1) -> str:
    return f"{100 * value:.{places}f}%".replace(".", ",")


def thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def category_name(code: str) -> str:
    if code == "uncategorized":
        return "Sem categoria"
    return " ".join(_ACCENTS.get(word, word) for word in code.split("_")).capitalize()


def describe_filters(filters: Filters) -> str:
    """Ex.: "estado RJ; nota 1 ou 2". Vazio quando não há filtro."""
    parts = [
        ("nota", map(str, filters.scores)),
        ("situação da entrega:", [DELIVERY[v].lower() for v in filters.delivery_status]),
        ("categoria", map(category_name, filters.categories)),
        ("estado", filters.states),
        ("compra a partir de", [f"{d:%d/%m/%Y}" for d in [filters.purchased_from] if d]),
        ("compra até", [f"{d:%d/%m/%Y}" for d in [filters.purchased_to] if d]),
    ]
    texts = [(name, " ou ".join(values)) for name, values in parts]
    return "; ".join(f"{name} {text}" for name, text in texts if text)
