"""Textos mostrados às pessoas: números, categorias e situação da entrega."""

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


def percent(value: float) -> str:
    return f"{100 * value:.1f}%".replace(".", ",")


def thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def category_name(code: str) -> str:
    if code == "uncategorized":
        return "Sem categoria"
    return " ".join(_ACCENTS.get(word, word) for word in code.split("_")).capitalize()
