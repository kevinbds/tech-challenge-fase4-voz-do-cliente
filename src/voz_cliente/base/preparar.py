"""Transforma as tabelas da Olist em documentos: uma avaliação com texto por documento."""

import re
import unicodedata
from pathlib import Path

import pandas as pd

SEM_CATEGORIA = "sem_categoria"
_LETRA = re.compile(r"[^\W\d_]")
_INVALIDO = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]")


def limpar(texto: str) -> str:
    """Normaliza espaços e caracteres inválidos. Acentos, negações e caixa são preservados."""
    texto = _INVALIDO.sub(" ", unicodedata.normalize("NFC", texto))
    return re.sub(r"\s+", " ", texto).strip()


def chave_repeticao(texto: str) -> str:
    """Forma usada só para reconhecer comentários iguais ("Muito bom!" e "muito bom")."""
    return re.sub(r"[\W_]+", " ", texto.lower()).strip()


def juntar_texto(titulo: str, mensagem: str) -> str:
    """Une título e mensagem. Campo sem nenhuma letra, como o título "10", é descartado."""
    titulo, mensagem = (t if _LETRA.search(t) else "" for t in (limpar(titulo), limpar(mensagem)))
    if titulo and mensagem and chave_repeticao(titulo) not in chave_repeticao(mensagem):
        return f"{titulo.rstrip('.')}. {mensagem}"
    return mensagem or titulo


def _ler(bruto: Path, nome: str) -> pd.DataFrame:
    return pd.read_csv(bruto / f"olist_{nome}_dataset.csv", dtype=str, keep_default_na=False)


def categoria_principal(itens: pd.DataFrame, produtos: pd.DataFrame) -> pd.Series:
    """Categoria do item mais caro de cada pedido."""
    tabela = itens.merge(
        produtos[["product_id", "product_category_name"]], on="product_id", how="left"
    )
    tabela["price"] = tabela["price"].astype(float)
    tabela = tabela.sort_values(
        ["order_id", "price", "order_item_id"], ascending=[True, False, True]
    )
    categoria = tabela.drop_duplicates("order_id").set_index("order_id")["product_category_name"]
    return categoria.fillna("").replace("", SEM_CATEGORIA)


def montar_pedidos(bruto: Path) -> pd.DataFrame:
    """Uma linha por pedido, com os metadados usados em filtros e análises."""
    pedidos = _ler(bruto, "orders").merge(
        _ler(bruto, "customers")[["customer_id", "customer_state"]],
        on="customer_id",
        how="left",
        validate="one_to_one",
    )
    entrega = pd.to_datetime(
        pedidos["order_delivered_customer_date"], errors="coerce"
    ).dt.normalize()
    previsto = pd.to_datetime(pedidos["order_estimated_delivery_date"]).dt.normalize()
    atraso = (entrega - previsto).dt.days
    situacao = pd.Series("no_prazo", index=pedidos.index)
    situacao[atraso > 0] = "atrasado"
    situacao[entrega.isna()] = "sem_entrega_registrada"
    categorias = categoria_principal(_ler(bruto, "order_items"), _ler(bruto, "products"))
    return pd.DataFrame(
        {
            "order_id": pedidos["order_id"],
            "compra": pd.to_datetime(pedidos["order_purchase_timestamp"]).dt.normalize(),
            "uf": pedidos["customer_state"],
            "categoria": pedidos["order_id"].map(categorias).fillna(SEM_CATEGORIA),
            "dias_atraso": atraso.astype("Int64"),
            "entrega": situacao,
        }
    )


def montar_avaliacoes(bruto: Path) -> pd.DataFrame:
    """Uma linha por avaliação.

    Há avaliações ligadas a mais de um pedido. Elas contam uma vez só e ficam com o pedido em
    pior situação: sem entrega registrada, depois o maior atraso.
    """
    avaliacoes = _ler(bruto, "order_reviews").merge(
        montar_pedidos(bruto), on="order_id", how="left", validate="many_to_one"
    )
    if avaliacoes["compra"].isna().any():
        raise ValueError("Há avaliação sem pedido correspondente")
    avaliacoes["_ordem"] = avaliacoes["dias_atraso"].astype("Float64").fillna(float("inf"))
    avaliacoes = avaliacoes.sort_values(
        ["review_id", "_ordem", "order_id"], ascending=[True, False, True]
    )
    avaliacoes["pedidos"] = avaliacoes.groupby("review_id")["order_id"].transform("size")
    avaliacoes = avaliacoes.drop_duplicates("review_id").reset_index(drop=True)
    textos = [
        juntar_texto(titulo, mensagem)
        for titulo, mensagem in zip(
            avaliacoes["review_comment_title"], avaliacoes["review_comment_message"], strict=True
        )
    ]
    return pd.DataFrame(
        {
            "id": avaliacoes["review_id"],
            "texto": textos,
            "nota": avaliacoes["review_score"].astype("int8"),
            "data": pd.to_datetime(avaliacoes["review_creation_date"]).dt.normalize(),
            "compra": avaliacoes["compra"],
            "uf": avaliacoes["uf"],
            "categoria": avaliacoes["categoria"],
            "entrega": avaliacoes["entrega"],
            "dias_atraso": avaliacoes["dias_atraso"],
            "pedidos": avaliacoes["pedidos"].astype("int8"),
        }
    )


def preparar(bruto: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Devolve todas as avaliações, os documentos com texto e a contagem de cada etapa."""
    linhas = _ler(bruto, "order_reviews")
    avaliacoes = montar_avaliacoes(bruto)
    documentos = avaliacoes[avaliacoes["texto"] != ""].reset_index(drop=True)
    documentos["repeticao"] = documentos["texto"].map(chave_repeticao)
    preenchido = (linhas["review_comment_message"].str.strip() != "") | (
        linhas["review_comment_title"].str.strip() != ""
    )
    com_texto = linhas.loc[preenchido, "review_id"].nunique()
    por_nota = avaliacoes["nota"].value_counts().sort_index()
    com_texto_por_nota = documentos["nota"].value_counts().reindex(por_nota.index, fill_value=0)
    relatorio = {
        "linhas_na_fonte": len(linhas),
        "avaliacoes_unicas": len(avaliacoes),
        "avaliacoes_em_mais_de_um_pedido": int((avaliacoes["pedidos"] > 1).sum()),
        "sem_titulo_nem_mensagem": len(avaliacoes) - com_texto,
        "texto_sem_nenhuma_letra": com_texto - len(documentos),
        "documentos": len(documentos),
        "textos_distintos": int(documentos["repeticao"].nunique()),
        "palavras_mediana": float(documentos["texto"].str.split().str.len().median()),
        "palavras_maximo": int(documentos["texto"].str.split().str.len().max()),
        "avaliacoes_por_nota": {str(n): int(q) for n, q in por_nota.items()},
        "documentos_por_nota": {str(n): int(q) for n, q in com_texto_por_nota.items()},
        "documentos_por_entrega": {
            str(s): int(q) for s, q in documentos["entrega"].value_counts().items()
        },
    }
    return avaliacoes, documentos, relatorio
