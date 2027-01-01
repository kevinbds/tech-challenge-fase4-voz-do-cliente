import hashlib
import zipfile

import pandas as pd
import pytest

from voz_cliente.base.baixar import extrair, faltando
from voz_cliente.base.preparar import juntar_texto, limpar, preparar


@pytest.fixture
def bruto(tmp_path):
    """Base mínima com os casos que já causaram duplicação ou perda na Olist."""
    pedidos = [
        # id, compra, entregue, previsto
        ("p1", "2018-01-01 10:00:00", "2018-01-10 23:50:00", "2018-01-10 00:00:00"),
        ("p2", "2018-01-02 10:00:00", "2018-01-15 08:00:00", "2018-01-10 00:00:00"),
        ("p3", "2018-01-03 10:00:00", "", "2018-01-10 00:00:00"),
        ("p4", "2018-01-04 10:00:00", "2018-01-05 08:00:00", "2018-01-10 00:00:00"),
    ]
    tabelas = {
        "orders": pd.DataFrame(
            [(p, f"c{p}", "delivered", c, e, v) for p, c, e, v in pedidos],
            columns=[
                "order_id",
                "customer_id",
                "order_status",
                "order_purchase_timestamp",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ],
        ),
        "customers": pd.DataFrame(
            [(f"c{p[0]}", "SP") for p in pedidos], columns=["customer_id", "customer_state"]
        ),
        "order_items": pd.DataFrame(
            [
                ("p1", "1", "barato", "5.0"),
                ("p1", "2", "caro", "90.0"),
                ("p2", "1", "vazio", "9.0"),
            ],
            columns=["order_id", "order_item_id", "product_id", "price"],
        ),
        "products": pd.DataFrame(
            [("barato", "artes"), ("caro", "perfumaria"), ("vazio", "")],
            columns=["product_id", "product_category_name"],
        ),
        "order_reviews": pd.DataFrame(
            [
                ("r1", "p1", "5", "10", "Muito bom!", "2018-01-11 00:00:00"),
                ("r2", "p2", "1", "", "Chegou\r\n\r\natrasado", "2018-01-16 00:00:00"),
                ("r2", "p3", "1", "", "Chegou\r\n\r\natrasado", "2018-01-16 00:00:00"),
                ("r3", "p4", "5", "", "muito bom", "2018-01-06 00:00:00"),
                ("r4", "p4", "4", "", "", "2018-01-06 00:00:00"),
                ("r5", "p4", "3", "", "👍 10", "2018-01-06 00:00:00"),
            ],
            columns=[
                "review_id",
                "order_id",
                "review_score",
                "review_comment_title",
                "review_comment_message",
                "review_creation_date",
            ],
        ),
    }
    for nome, tabela in tabelas.items():
        tabela.to_csv(tmp_path / f"olist_{nome}_dataset.csv", index=False)
    return tmp_path


def test_limpeza_preserva_acento_e_negacao():
    assert limpar("  Não\r\n\r\nrecebi\x00 o  produto ") == "Não recebi o produto"


@pytest.mark.parametrize(
    ("titulo", "mensagem", "esperado"),
    [
        ("Recomendo", "", "Recomendo"),
        ("Atraso.", "Demorou um mês", "Atraso. Demorou um mês"),
        ("recomendo", "Recomendo a loja", "Recomendo a loja"),
        ("10", "Gostei", "Gostei"),
        ("", "...", ""),
    ],
)
def test_titulo_e_mensagem(titulo, mensagem, esperado):
    assert juntar_texto(titulo, mensagem) == esperado


def test_avaliacao_em_dois_pedidos_conta_uma_vez_com_a_pior_situacao(bruto):
    _, documentos, relatorio = preparar(bruto)
    assert documentos["id"].is_unique
    repetida = documentos.set_index("id").loc["r2"]
    assert (repetida["pedidos"], repetida["entrega"]) == (2, "sem_entrega_registrada")
    assert relatorio["avaliacoes_em_mais_de_um_pedido"] == 1


def test_varios_itens_nao_duplicam_e_vale_a_categoria_do_mais_caro(bruto):
    _, documentos, _ = preparar(bruto)
    assert documentos.set_index("id")["categoria"].to_dict() == {
        "r1": "perfumaria",
        "r2": "sem_categoria",
        "r3": "sem_categoria",
    }


def test_entrega_no_dia_previsto_nao_e_atraso(bruto):
    _, documentos, _ = preparar(bruto)
    primeira = documentos.set_index("id").loc["r1"]
    assert (primeira["dias_atraso"], primeira["entrega"]) == (0, "no_prazo")


def test_contagens_fecham(bruto):
    avaliacoes, documentos, r = preparar(bruto)
    descartadas = r["sem_titulo_nem_mensagem"] + r["texto_sem_nenhuma_letra"]
    assert r["avaliacoes_unicas"] == descartadas + r["documentos"] == len(avaliacoes) == 5
    assert sum(r["documentos_por_nota"].values()) == len(documentos) == 3
    assert r["textos_distintos"] == 2


def test_arquivo_diferente_do_registrado_e_recusado(tmp_path):
    pacote = tmp_path / "base.zip"
    with zipfile.ZipFile(pacote, "w") as zip_:
        zip_.writestr("a.csv", "conteudo")
    destino = tmp_path / "bruto"
    with pytest.raises(ValueError, match="a.csv"):
        extrair(pacote, destino, {"a.csv": "0" * 64})
    assert list(destino.iterdir()) == []
    certo = {"a.csv": hashlib.sha256(b"conteudo").hexdigest()}
    extrair(pacote, destino, certo)
    assert faltando(destino, certo) == []
