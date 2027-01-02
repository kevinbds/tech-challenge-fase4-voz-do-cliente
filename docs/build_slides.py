"""Gera docs/apresentacao.html com os números de reports/. Depois, build_pdf.py faz o PDF."""

import json
from pathlib import Path

from voice_of_customer.formatting import thousands

HERE = Path(__file__).parent
REPORTS = HERE.parent / "reports"
AUTHOR = "Kevin Barreto da Silva · RM374637"


def report(name: str) -> dict:
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


def cover() -> str:
    return """<h1 style="margin-top:210px">Voz do cliente</h1>
<p class="lead">Perguntas de gestores respondidas com o que os clientes escreveram, e com a prova
ao lado.</p>
<p class="muted" style="margin-top:60px">Tech Challenge, fase 4 · FIAP Pós-Tech AI Scientist</p>"""


def problem() -> str:
    base = report("knowledge_base")
    return f"""<h2>A nota diz que o cliente está insatisfeito. O comentário diz por quê.</h2>
<div class="row">
<div><p class="big">{thousands(base["unique_reviews"])}</p><p>avaliações de compras feitas
entre 2016 e 2018</p></div>
<div><p class="big">{thousands(base["documents"])}</p><p>têm um comentário escrito</p></div>
<div><p class="big">{base["median_words"]:.0f} palavras</p><p>é o tamanho mais comum de um
comentário</p></div>
</div>
<div class="clear" style="margin-top:80px"><p>Ninguém lê 42 mil comentários antes de uma reunião.
O gestor precisa perguntar em português, receber uma resposta curta e poder conferir de onde ela
veio.</p></div>"""


def knowledge_base() -> str:
    base = report("knowledge_base")
    rows = [
        (
            "Seleção",
            "Entram as avaliações com texto. As outras contam só nas estatísticas por nota.",
        ),
        ("Limpeza", "Corrijo espaços e caracteres. Acentos e “não” ficam: mudam o sentido."),
        ("Ausentes", "Não invento valor. Produto sem categoria fica marcado assim."),
        ("Documento", "Uma avaliação por documento. Os textos são curtos demais para dividir."),
        ("Repetidos", "Contam na frequência, mas aparecem uma vez só entre as provas."),
    ]
    body = "".join(f"<tr><td><b>{name}</b></td><td>{text}</td></tr>" for name, text in rows)
    return f"""<h2>A base: de {thousands(base["source_rows"])} linhas a
{thousands(base["documents"])} documentos</h2>
<table class="clear">{body}</table>
<p class="clear muted" style="margin-top:36px">Cada documento leva nota, data da compra, categoria,
estado e situação da entrega.</p>"""


def architecture() -> str:
    steps = [
        ("1. Pergunta", "O modelo de linguagem identifica o tipo e os filtros."),
        ("2. Duas buscas", "Por palavras (BM25) e por significado (embeddings BGE-M3)."),
        ("3. Seleção", "Junto as listas e um segundo modelo reordena os 50 melhores."),
        ("4. Contexto", "Até 12 comentários diferentes, numerados."),
        ("5. Resposta", "O Qwen escreve e cita o número de cada comentário."),
        ("6. Conferência", "Frase sem prova válida é descartada. Sem base, o sistema recusa."),
    ]
    body = "".join(f'<div class="step"><b>{name}</b><p>{text}</p></div>' for name, text in steps)
    return f"""<h2>Do que o gestor pergunta até a resposta com prova</h2>
<div class="steps">{body}</div>
<div class="row clear" style="margin-top:56px">
<div class="card"><b>“O que dizem sobre...?”</b><p>Segue o caminho acima: busca os comentários do
assunto.</p></div>
<div class="card"><b>“Qual o problema mais comum?”</b><p>Doze comentários não medem isso. Aqui o
sistema conta os temas em toda a base.</p></div>
</div>"""


SLIDES = [(cover, "dark"), (problem, ""), (knowledge_base, ""), (architecture, "")]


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
