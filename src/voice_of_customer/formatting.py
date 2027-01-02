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


# Nomes escritos como na tela de uma loja. Os que não estão aqui saem de category_name.
_LABELS = {
    "agro_industria_e_comercio": "Agro, indústria e comércio",
    "alimentos_bebidas": "Alimentos e bebidas",
    "artigos_de_natal": "Artigos de Natal",
    "audio": "Áudio",
    "beleza_saude": "Beleza e saúde",
    "cama_mesa_banho": "Cama, mesa e banho",
    "casa_conforto": "Casa e conforto",
    "casa_conforto_2": "Casa e conforto 2",
    "casa_construcao": "Casa e construção",
    "cds_dvds_musicais": "CDs e DVDs musicais",
    "cine_foto": "Cinema e foto",
    "climatizacao": "Climatização",
    "consoles_games": "Consoles e games",
    "construcao_ferramentas_construcao": "Construção: ferramentas de construção",
    "construcao_ferramentas_ferramentas": "Construção: ferramentas",
    "construcao_ferramentas_iluminacao": "Construção: iluminação",
    "construcao_ferramentas_jardim": "Construção: jardim",
    "construcao_ferramentas_seguranca": "Construção: segurança",
    "dvds_blu_ray": "DVDs e Blu-ray",
    "esporte_lazer": "Esporte e lazer",
    "fashion_bolsas_e_acessorios": "Moda: bolsas e acessórios",
    "fashion_calcados": "Moda: calçados",
    "fashion_esporte": "Moda: esporte",
    "fashion_roupa_feminina": "Moda: roupa feminina",
    "fashion_roupa_infanto_juvenil": "Moda: roupa infantojuvenil",
    "fashion_roupa_masculina": "Moda: roupa masculina",
    "fashion_underwear_e_moda_praia": "Moda: roupa íntima e praia",
    "ferramentas_jardim": "Ferramentas de jardim",
    "fraldas_higiene": "Fraldas e higiene",
    "industria_comercio_e_negocios": "Indústria, comércio e negócios",
    "informatica_acessorios": "Informática e acessórios",
    "livros_interesse_geral": "Livros de interesse geral",
    "malas_acessorios": "Malas e acessórios",
    "market_place": "Marketplace",
    "moveis_colchao_e_estofado": "Móveis: colchão e estofado",
    "moveis_cozinha_area_de_servico_jantar_e_jardim": "Móveis de cozinha, serviço e jardim",
    "moveis_decoracao": "Móveis e decoração",
    "moveis_escritorio": "Móveis de escritório",
    "moveis_quarto": "Móveis de quarto",
    "moveis_sala": "Móveis de sala",
    "pc_gamer": "PC gamer",
    "pcs": "Computadores",
    "portateis_casa_forno_e_cafe": "Portáteis de casa, forno e café",
    "portateis_cozinha_e_preparadores_de_alimentos": "Portáteis de cozinha",
    "relogios_presentes": "Relógios e presentes",
    "seguros_e_servicos": "Seguros e serviços",
    "tablets_impressao_imagem": "Tablets, impressão e imagem",
}


def percent(value: float, places: int = 1) -> str:
    return f"{100 * value:.{places}f}%".replace(".", ",")


def thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def category_name(code: str) -> str:
    """Nome enviado ao modelo. Mudar aqui pede nova medida das respostas."""
    if code == "uncategorized":
        return "Sem categoria"
    return " ".join(_ACCENTS.get(word, word) for word in code.split("_")).capitalize()


def category_label(code: str) -> str:
    """Nome mostrado às pessoas, na tela e no relatório."""
    return _LABELS.get(code) or category_name(code)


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
