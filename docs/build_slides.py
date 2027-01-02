"""Gera docs/apresentacao.html com os números de reports/. Depois, build_pdf.py faz o PDF."""

import json
from pathlib import Path

from charts import bars

from voice_of_customer.formatting import percent, thousands

HERE = Path(__file__).parent
REPORTS = HERE.parent / "reports"
AUTHOR = "Kevin Barreto da Silva · RM374637"


def report(name: str) -> dict:
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


def decimal(value: float, places: int = 1) -> str:
    return f"{value:.{places}f}".replace(".", ",").replace("-", "−")


def counted(value: dict) -> str:
    return f"{value['hits']} de {value['total']}"


def table(head: list[str], rows: list[tuple], style: str = "") -> str:
    titles = "".join(f"<th>{name}</th>" for name in head)
    body = "".join(f"<tr>{''.join(f'<td>{cell}</td>' for cell in row)}</tr>" for row in rows)
    return f'<table class="{style}"><tr>{titles}</tr>{body}</table>'


def cover() -> str:
    return """<h1 style="margin-top:230px">Voz do cliente</h1>
<p class="lead">O gestor pergunta em português. A resposta vem do que os clientes escreveram, com
os comentários ao lado para conferir.</p>
<p class="muted" style="margin-top:60px">Tech Challenge, fase 4 · FIAP Pós-Tech AI Scientist</p>"""


def problem() -> str:
    base = report("knowledge_base")
    return f"""<h2>A nota mostra que o cliente ficou insatisfeito. O comentário conta o motivo.</h2>
<div class="row" style="margin-top:70px">
<div><p class="big">{thousands(base["unique_reviews"])}</p><p>avaliações de compras feitas
entre 2016 e 2018</p></div>
<div><p class="big">{thousands(base["documents"])}</p><p>têm um comentário escrito</p></div>
<div><p class="big">{base["median_words"]:.0f} palavras</p><p>ou menos em metade dos
comentários</p></div>
</div>
<div class="clear" style="margin-top:100px"><p class="lead" style="margin:0">Ninguém lê 42 mil
comentários antes de uma reunião. O gestor precisa perguntar, receber uma resposta curta e poder
conferir de onde ela veio.</p></div>"""


def knowledge_base() -> str:
    base = report("knowledge_base")
    rows = [
        ("Seleção", "Entram as avaliações com texto. As outras contam só nos totais por nota."),
        ("Limpeza", "Corrijo espaços e caracteres. Acentos e “não” ficam, porque mudam o sentido."),
        ("Dados ausentes", "Não invento valor. Produto sem categoria fica marcado assim."),
        ("Divisão", "Uma avaliação é um documento. Os textos são curtos demais para dividir."),
        ("Repetidos", "Contam na frequência, mas aparecem uma vez só entre as provas."),
        ("Dados do pedido", "Nota, data, categoria, estado e situação da entrega viram filtros."),
    ]
    body = "".join(f"<tr><td><b>{name}</b></td><td>{text}</td></tr>" for name, text in rows)
    return f"""<h2>A base: de {thousands(base["source_rows"])} linhas a
{thousands(base["documents"])} documentos</h2>
<table class="clear roomy">{body}</table>"""


def architecture() -> str:
    steps = [
        ("1. Pergunta", "O Qwen lê o tipo e os filtros, e reescreve o assunto."),
        ("2. Duas buscas", "Por palavras (BM25) e por significado (BGE-M3 no ChromaDB)."),
        ("3. Seleção", "Junto as listas, e outro modelo reordena os 50 melhores."),
        ("4. Contexto", "Até 12 comentários diferentes, numerados."),
        ("5. Resposta", "O Qwen escreve e cita os comentários que usou."),
        ("6. Conferência", "Frase sem comentário válido sai. Sem base, o sistema recusa."),
    ]
    body = "".join(f'<div class="step"><b>{name}</b><p>{text}</p></div>' for name, text in steps)
    return f"""<h2>Da pergunta do gestor até a resposta com prova</h2>
<div class="steps">{body}</div>
<div class="row clear" style="margin-top:60px">
<div class="card"><b>“O que dizem sobre a entrega?”</b><p>Pede relatos. Segue o caminho acima e
traz os comentários do assunto.</p></div>
<div class="card"><b>“Qual é o problema mais comum?”</b><p>Pede contagem. Doze comentários não
medem isso, então o sistema conta os temas em toda a base.</p></div>
</div>
<p class="clear muted" style="margin-top:36px">Escolhi modelos abertos que cabem em uma placa de 16
GB. Tudo roda no meu computador, sem serviço pago.</p>"""


def search() -> str:
    data = report("search")
    names = {
        "bm25": "Só palavras (BM25)",
        "minilm": "Só significado (MiniLM)",
        "bge-m3": "Só significado (BGE-M3)",
        "hybrid": "As duas juntas",
        "hybrid_rerank": "+ reordenação",
        "hybrid_rerank_rewrite": "+ pergunta reescrita (em uso)",
    }
    rows = [
        {
            "label": name,
            "value": data["test"][code]["precision"]["mean"] * 10,
            "low": data["test"][code]["precision"]["low"] * 10,
            "high": data["test"][code]["precision"]["high"] * 10,
            "text": decimal(data["test"][code]["precision"]["mean"] * 10),
            "strong": code == "hybrid_rerank_rewrite",
        }
        for code, name in names.items()
    ]
    refused = report("limits")["without_rewrite"]["0.02"]["refused_by_mistake"]
    filtered = data["test_with_filters"]
    with_filters = filtered["hybrid_rerank"]["precision"]["mean"] * 10
    without = filtered["hybrid_rerank_unfiltered"]["precision"]["mean"] * 10
    return f"""<h2>Juntar as duas buscas traz mais comentários úteis</h2>
<p class="muted">De cada 10 comentários trazidos, quantos ajudam a responder. 25 perguntas de
teste; o traço é a margem de erro.</p>
<div class="split" style="margin-top:30px">
<div>{bars(rows, "Comentários úteis em cada 10", 880, 370)}
<p style="margin-top:34px">Reescrever a pergunta não melhorou a ordem. Só evitou
{refused["hits"]} recusas por engano em {refused["total"]} perguntas. Na próxima versão, eu testaria
sem ela.</p></div>
<div class="card"><b>Os filtros fazem diferença</b><p>O cliente quase nunca escreve o estado ou a
categoria. Isso vem do pedido.</p>
<p style="margin-top:18px"><span class="big">{decimal(without)} → {decimal(with_filters)}</span></p>
<p>úteis em cada 10, sem e com filtros, em 7 perguntas e sem reescrita. Comentário de outro estado
ou categoria conta como erro.</p></div></div>"""


def topics() -> str:
    data = report("topics")["methods"]
    names = {
        "clusters": "Agrupamento automático",
        "keywords": "Lista de palavras-chave",
        "classifier": "Classificador treinado",
        "llm": "Modelo de linguagem (Qwen)",
    }
    rows = [
        {
            "label": name,
            "value": data[code]["f1"]["mean"],
            "low": data[code]["f1"]["low"],
            "high": data[code]["f1"]["high"],
            "text": decimal(data[code]["f1"]["mean"], 2),
            "strong": code == "llm",
        }
        for code, name in names.items()
    ]
    return f"""<h2>Para contar, o sistema marcou o tema dos 42 mil comentários</h2>
<p class="muted">Nota F1 em 200 comentários de teste. Ela junta acerto e cobertura, e 1 é
perfeito.</p>
<div class="clear" style="margin-top:40px">
{bars(rows, "F1 de cada forma de marcar temas", 960)}</div>
<p class="clear" style="margin-top:44px">Testei quatro formas com os mesmos comentários. Escolhi a
que mais acertou. O ponto fraco é o tema “atendimento”: de cada 10 marcados, cerca de 7 estão
certos.</p>"""


def demo(title: str, image: str, note: str) -> str:
    return f"""<h2 class="small">{title}</h2>
<img class="shot" src="telas/{image}.png" alt="{title}">
<p class="side">{note}</p>"""


def demo_frequency() -> str:
    return demo(
        "Demonstração: quais são os problemas nas notas baixas?",
        "frequencia",
        "O filtro de nota veio da pergunta. A conta usa todos os comentários de nota 1 e 2.",
    )


def demo_reports() -> str:
    return demo(
        "Demonstração: o que dizem das cadeiras com nota baixa?",
        "relatos",
        "A categoria e a nota vieram da pergunta e viraram filtro. Cada frase aponta os "
        "comentários de onde saiu.",
    )


def demo_refusal() -> str:
    return demo(
        "Demonstração: e quando não há resposta?",
        "recusa",
        "O Pix ainda não existia em 2018. O sistema procura, só acha comentários parecidos e "
        "avisa que não bastam.",
    )


def answers() -> str:
    data = report("answers")["summary"]
    final, test = data["final"], data["test"]

    def show(part: dict, key: str) -> str:
        return counted(part[key]) if "hits" in part[key] else percent(part[key]["mean"], 0)

    questions = [
        ("Entendeu o tipo da pergunta", "kind_ok"),
        ("Leu os filtros, quando a pergunta pedia", "filters_ok"),
        ("Recusou quando não havia relato", "refused_no_evidence"),
        ("Recusou o que foge dos comentários", "refused_out_of_scope"),
        ("Recusou por engano", "refused_by_mistake"),
        ("Frases com apoio completo nos comentários", "fully_supported"),
        ("Respostas que tratam do que foi perguntado", "useful"),
    ]
    rows = [(name, f"<b>{show(final, key)}</b>", show(test, key)) for name, key in questions]
    head = ["", f"{final['questions']} perguntas inéditas", f"{test['questions']} de teste"]
    return f"""<h2>Como o sistema foi em perguntas que nunca tinha visto</h2>
<div class="clear">{table(head, rows, "numbers")}</div>
<p class="clear" style="margin-top:40px">O ponto fraco é ler os filtros. Por isso eles aparecem na
tela, e o gestor pode corrigir e refazer a busca.</p>"""


def findings() -> str:
    data = report("management")
    low = data["low_scores"]
    rows = sorted(
        (t for t in data["topics"] if t["share_of_low_scores"] > 0.1),
        key=lambda t: -t["share_of_low_scores"],
    )
    chart = [
        {
            "label": t["label"],
            "value": t["share_of_low_scores"],
            "text": percent(t["share_of_low_scores"]),
            "strong": t["topic"] in ("not_received", "late_delivery"),
        }
        for t in rows
    ]
    scores = data["scores_by_delivery"]
    return f"""<h2>A nota baixa aparece junto do atraso, mas ele não explica tudo</h2>
<p class="muted">Temas nos {thousands(low["comments"])} comentários de nota 1 ou 2. Um comentário
pode ter mais de um tema.</p>
<div class="split" style="margin-top:30px">
<div>{bars(chart, "Temas nas notas 1 e 2", 880, 370)}</div>
<div><p class="big">{percent(scores["on_time"]["low_scores"], 0)} →
{percent(scores["late"]["low_scores"], 0)}</p><p>das avaliações têm nota 1 ou 2: a primeira taxa é
no prazo, a segunda é com atraso</p>
<p class="big" style="margin-top:36px">{percent(low["on_time"], 0)}</p><p>das notas 1 e 2 são de
pedidos que chegaram no prazo, porque eles são a maioria</p></div></div>"""


def limits() -> str:
    data = report("topics")["llm_by_topic"]
    check = report("search")["judge_check"]
    service = next(t for t in data if t["topic"] == "service_or_refund")
    rows = [
        (
            "A busca sozinha não sabia contar",
            "Separei perguntas de contagem e de relato.",
        ),
        (
            "O modelo escrevia “muitos clientes”",
            "Ele só vê 12 comentários. O número agora vem do código.",
        ),
        (
            "O modelo local às vezes lia mal a categoria",
            "Passei a enviar a lista das categorias que existem.",
        ),
        (
            "Avaliar à mão levaria semanas",
            f"Um modelo deu as notas. Em {check['pairs']} delas, outra IA concordou em "
            f"{percent(check['same'], 0)}.",
        ),
    ]
    return f"""<h2>O que deu trabalho e o que ainda é limite</h2>
<div class="clear">{table(["Desafio", "Decisão"], rows, "roomy")}</div>
<p class="clear" style="margin-top:28px"><b>Limites.</b> Os comentários são de 2016 a 2018. Os
rótulos e as notas dos testes foram feitos por IA, e falta a revisão de pessoas. No tema
“atendimento”, {percent(service["precision"], 0)} do que o sistema marca está certo. Os números
mostram o que aparece junto, e não a causa.</p>"""


def seller_part(data: dict, topic: str, category: str) -> tuple[int, int]:
    """Casos do maior vendedor da categoria e total de casos dela."""
    rows = data["categories"][topic]["above_average"]
    row = next(r for r in rows if r["category"] == category)
    return row["top_seller"]["comments"], row["comments"]


def recommendations() -> str:
    data = report("management")
    timing, low, peak = data["not_received_timing"], data["low_scores"], data["late_peak"]
    scores = data["scores_by_delivery"]
    chairs, all_chairs = seller_part(data, "defect_or_quality", "moveis_escritorio")
    wrong, all_wrong = seller_part(data, "wrong_item", "eletrodomesticos")
    rows = [
        (
            "1",
            "Atendimento",
            "Avisar o cliente no dia em que o prazo vence, antes de pedir a avaliação.",
            f"Nos atrasados, quem avalia antes de receber dá "
            f"{decimal(scores['late_before_arrival']['mean_score'])}. Quem avalia depois dá "
            f"{decimal(scores['late_after_arrival']['mean_score'])}.",
        ),
        (
            "2",
            "Gestão de vendedores",
            "Cobrar um plano de dois vendedores: um de móveis de escritório e um de "
            "eletrodomésticos.",
            f"Um tem {chairs} dos {all_chairs} defeitos da categoria. O outro, {wrong} dos "
            f"{all_wrong} produtos errados.",
        ),
        (
            "3",
            "Logística",
            "Conferir com a transportadora as entregas que o cliente diz não ter recebido.",
            f"Até {thousands(timing['on_time']['after_delivery'])} comentários a conferir, em "
            "pedidos dados como entregues no prazo.",
        ),
        (
            "4",
            "Atendimento",
            "Dar prazo de resposta e avisar o cliente até resolver.",
            f"O tema está em {percent(low['service_topic'])} dos comentários de nota 1 e 2.",
        ),
        (
            "5",
            "Logística",
            "Preparar um plano para os meses de pico, começando pelo Rio de Janeiro.",
            f"De novembro a março, o Rio teve {percent(peak['rio_in_peak']['share'], 0)} de "
            f"atraso, e o resto do país, {percent(peak['others_in_peak']['share'], 0)}.",
        ),
    ]
    return f"""<h2>O que eu faria primeiro, e com qual prova</h2>
<div class="clear">{table(["", "Quem", "O que fazer", "Prova"], rows, "actions")}</div>"""


SLIDES = [
    (cover, "dark"),
    (problem, ""),
    (knowledge_base, ""),
    (architecture, ""),
    (search, ""),
    (topics, ""),
    (demo_frequency, ""),
    (demo_reports, ""),
    (demo_refusal, ""),
    (answers, ""),
    (findings, ""),
    (limits, ""),
    (recommendations, ""),
]


def build() -> Path:
    pages = []
    for number, (content, style) in enumerate(SLIDES, 1):
        pages.append(
            f'<section class="slide {style}">{content()}'
            f"<footer><span>{AUTHOR}</span><span>{number} / {len(SLIDES)}</span></footer></section>"
        )
    path = HERE / "apresentacao.html"
    path.write_text(
        '<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8">'
        "<title>Voz do cliente</title>"
        f'<link rel="stylesheet" href="slides.css"></head><body>{"".join(pages)}</body></html>',
        encoding="utf-8",
        newline="\n",
    )
    return path


if __name__ == "__main__":
    print(build())
