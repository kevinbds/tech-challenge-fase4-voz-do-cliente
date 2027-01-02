"""Gera docs/relatorio.html com os números de reports/. Depois, build_pdf.py faz o PDF."""

from html import escape
from pathlib import Path

from build_slides import decimal, report, table
from charts import bars

from voice_of_customer.formatting import DELIVERY, category_name, percent, thousands
from voice_of_customer.topics.taxonomy import TOPICS

HERE = Path(__file__).parent
REPOSITORY = "github.com/kevinbds/tech-challenge-fase4-voz-do-cliente"
ENGINES = {
    "bm25": "Palavras (BM25)",
    "minilm": "Significado (MiniLM)",
    "bge-m3": "Significado (BGE-M3)",
    "hybrid": "As duas juntas",
    "hybrid_rerank": "Juntas e reordenadas",
    "hybrid_rerank_rewrite": "Juntas, reordenadas, com a pergunta reescrita",
    "hybrid_rerank_unfiltered": "Juntas e reordenadas, sem filtros",
}
CATEGORIES = {
    "moveis_escritorio": "Móveis de escritório",
    "moveis_decoracao": "Móveis e decoração",
    "informatica_acessorios": "Informática e acessórios",
    "relogios_presentes": "Relógios e presentes",
    "cama_mesa_banho": "Cama, mesa e banho",
    "ferramentas_jardim": "Ferramentas de jardim",
}
EXAMPLES = ("f08", "r15", "n10", "o08")


def with_interval(value: dict, places: int = 3) -> str:
    low, high = decimal(value["low"], places), decimal(value["high"], places)
    return f"{decimal(value['mean'], places)} [{low}; {high}]"


def percent_interval(value: dict) -> str:
    return f"{percent(value['mean'])} [{percent(value['low'])}; {percent(value['high'])}]"


def summary() -> str:
    base, final = report("knowledge_base"), report("answers")["summary"]["final"]
    return f"""<h2>1. Resumo</h2>
<p>O gestor de uma loja online tem {thousands(base["documents"])} comentários de clientes e não tem
tempo de ler. Este projeto responde a perguntas em português usando só esses comentários, mostra
quais foram usados e avisa quando eles não bastam.</p>
<p>O sistema trata dois tipos de pergunta de formas diferentes. “O que dizem sobre a entrega?” pede
relatos, e a resposta vem dos comentários encontrados pela busca. “Qual é o problema mais comum?”
pede uma contagem. Doze comentários não servem para isso, então a resposta vem dos temas contados
em toda a base.</p>
<p>Em {final["questions"]} perguntas que só foram usadas depois que o sistema ficou pronto,
{percent(final["fully_supported"]["mean"])} das frases tiveram apoio completo nos comentários
citados. O sistema recusou {final["refused_no_evidence"].replace("/", " de ")} perguntas sem relato
na base e {final["refused_out_of_scope"].replace("/", " de ")} perguntas que fogem do que um
comentário pode contar.</p>"""


def knowledge_base() -> str:
    base = report("knowledge_base")
    rows = [
        ("Linhas na fonte", thousands(base["source_rows"])),
        ("Avaliações únicas", thousands(base["unique_reviews"])),
        ("Documentos na base", thousands(base["documents"])),
        ("Textos distintos", thousands(base["distinct_texts"])),
    ]
    return f"""<h2>2. Base de conhecimento</h2>
<p>Os dados são as avaliações públicas da Olist, de setembro de 2016 a outubro de 2018. Juntei a
cada avaliação a data da compra, a categoria do produto, o estado do cliente e a situação da
entrega.</p>
{table(["Etapa", "Quantidade"], rows, "num")}
<ul>
<li><b>Seleção.</b> Só vira documento a avaliação que tem texto. As demais ficam nos totais por
nota, para não perder a visão de quem não escreveu.</li>
<li><b>Limpeza.</b> Corrijo espaços e caracteres inválidos. Acentos e negações ficam, porque
“recebi” e “não recebi” são relatos opostos.</li>
<li><b>Dados ausentes.</b> Nada é preenchido. Produto sem categoria fica marcado como sem
categoria.</li>
<li><b>Divisão.</b> Cada avaliação é um documento. Metade dos textos tem até
{base["median_words"]:.0f} palavras e o maior tem {base["max_words"]}. Dividir separaria o problema
do resto da história.</li>
<li><b>Repetidos.</b> Todos contam na frequência. Entre as provas de uma resposta, textos iguais
aparecem uma vez só.</li>
<li><b>Dados do pedido.</b> Nota, data, categoria, estado e situação da entrega funcionam como
filtros. A seção 4 mede quanto eles ajudam.</li>
</ul>"""


def architecture() -> str:
    rows = [
        (
            "Leitura da pergunta",
            "Qwen 3.5 9B, no Ollama",
            "Diz se a pergunta pede relato, contagem ou se foge dos comentários. Também tira os "
            "filtros e reescreve o assunto em poucas palavras.",
        ),
        (
            "Busca por palavras",
            "BM25",
            "Acha o termo exato. Ignora acentos e terminações, e mantém o “não”.",
        ),
        (
            "Busca por significado",
            "BGE-M3 e ChromaDB",
            "Acha quem disse a mesma coisa com outras palavras.",
        ),
        (
            "Junção",
            "RRF",
            "Junta as listas pela posição de cada comentário, porque as notas das duas buscas têm "
            "escalas diferentes.",
        ),
        (
            "Reordenação",
            "BGE Reranker v2-m3",
            "Lê pergunta e comentário juntos e reordena os 50 primeiros.",
        ),
        (
            "Resposta",
            "Qwen 3.5 9B",
            "Recebe até 12 comentários numerados e escreve frases que citam esses números.",
        ),
        (
            "Conferência",
            "Regras em Python",
            "Tira frase sem comentário válido ou com número que não está na pergunta nem nos "
            "comentários. Se nada sobra, o sistema recusa.",
        ),
    ]
    return f"""<h2>3. Arquitetura</h2>
<p>Tudo roda no próprio computador, em uma placa de 16 GB. Não há serviço pago nem envio de dados
para fora.</p>
{table(["Parte", "Tecnologia", "O que faz"], rows)}
<h3>Perguntas de contagem</h3>
<p>Cada comentário da base recebeu antes um ou mais temas de uma lista de {len(TOPICS)}. Na hora da
pergunta, o código conta os temas com os filtros pedidos, e a busca traz exemplos de cada um. O
modelo de linguagem nunca calcula: ele só descreve os exemplos.</p>
<p>Quem está insatisfeito escreve mais. Por isso a tela mostra também a frequência corrigida, que dá
a cada nota o peso que ela tem entre todas as avaliações.</p>"""


def search() -> str:
    data = report("search")
    rows = [
        (
            name,
            decimal(data["test"][code]["precision"]["mean"], 3),
            decimal(data["test"][code]["recall"]["mean"], 3),
            with_interval(data["test"][code]["ndcg"]),
        )
        for code, name in ENGINES.items()
    ]
    difference = data["test"]["hybrid_rerank_rewrite"]["ndcg_minus_baseline"]
    filtered = data["test_with_filters"]
    check = data["judge_check"]
    return f"""<h2>4. Medida da busca</h2>
<p>Comparei sete formas de buscar com as mesmas 25 perguntas de teste. Um segundo modelo, o Gemma 4
12B, deu nota a {thousands(data["pairs"])} pares de pergunta e comentário. Antes disso, uma amostra
de {check["pairs"]} pares recebeu notas de outra IA, e {percent(check["same"], 0)} bateram com as do
Gemma (kappa {decimal(check["kappa"], 2)}).</p>
{table(["Busca", "Precisão@10", "Recall@10", "nDCG@10"], rows, "num")}
<p class="caption">Precisão@10 é a parte útil entre os 10 primeiros. Recall@10 é a parte dos
comentários úteis conhecidos que apareceu entre os 10. nDCG@10 também dá valor à ordem. Entre
colchetes, intervalo de 95%.</p>
<p>Juntar as buscas e reordenar foi melhor que usar só palavras ou só significado. A pergunta
reescrita não melhorou a ordem. No ajuste ela empatou, e no teste ficou um pouco abaixo (diferença
de {with_interval(difference)} no nDCG, que pode ser acaso). Ela continua em uso por outro
motivo: sem ela, o reordenador dava relevância quase zero a comentários certos, e é essa nota
que decide a recusa. No ajuste, as recusas por engano caíram de 2 para 1 em 11 perguntas. Decidi só
com as perguntas de ajuste.</p>
<p>Os dados do pedido têm efeito claro. Nas 7 perguntas de teste com filtro, a precisão cai de
{decimal(filtered["hybrid_rerank"]["precision"]["mean"], 3)} para
{decimal(filtered["hybrid_rerank_unfiltered"]["precision"]["mean"], 3)} quando os filtros saem. O
cliente quase nunca escreve o estado ou a categoria no comentário.</p>"""


def topics() -> str:
    data = report("topics")
    names = {
        "clusters": "Agrupamento automático",
        "keywords": "Lista de palavras-chave",
        "classifier": "Classificador treinado",
        "llm": "Modelo de linguagem (Qwen)",
    }
    rows = [
        {
            "label": name,
            "value": data["methods"][code]["f1"]["mean"],
            "low": data["methods"][code]["f1"]["low"],
            "high": data["methods"][code]["f1"]["high"],
            "text": decimal(data["methods"][code]["f1"]["mean"], 2),
            "strong": code == "llm",
        }
        for code, name in names.items()
    ]
    detail = [
        (
            TOPICS[t["topic"]].label,
            decimal(t["precision"], 2),
            decimal(t["recall"], 2),
            percent(t["gold_share"]),
            percent(t["model_share"]),
        )
        for t in data["llm_by_topic"]
    ]
    head = ["Tema", "Precisão", "Recall", "Frequência nos rótulos", "Frequência do sistema"]
    return f"""<h2>5. Medida dos temas</h2>
<p>Um assistente de IA rotulou 400 comentários, metade para ajuste e metade para teste. Quatro
formas de marcar
temas foram comparadas nos mesmos {data["test_size"]} comentários de teste.</p>
{bars(rows, "F1 de cada forma de marcar temas")}
<p class="caption">F1 junta precisão e recall, e 1 é perfeito. O valor é o da amostra, que tem mais
comentários de nota baixa do que a base. O traço é o intervalo de 95%.</p>
{table(head, detail, "num")}
<p>As duas últimas colunas são próximas em quase todos os temas, e isso importa mais para a contagem
do que acertar cada comentário. O tema de atendimento é o que mais erra: parte do que ele marca não
é sobre atendimento. O tema “outro” tem poucos exemplos e serve só para o que sobra.</p>"""


def answers() -> str:
    data = report("answers")
    final, test = data["summary"]["final"], data["summary"]["test"]
    limits = report("limits")["limits"]

    def show(part: dict, key: str) -> str:
        value = part[key]
        if isinstance(value, str):
            return value.replace("/", " de ")
        return percent_interval(value)

    questions = [
        ("Entendeu o tipo da pergunta", "kind_ok"),
        ("Leu os filtros certos", "filters_ok"),
        ("Recusou quando não havia relato", "refused_no_evidence"),
        ("Recusou o que foge dos comentários", "refused_out_of_scope"),
        ("Recusou por engano", "refused_by_mistake"),
        ("Frases com apoio completo", "fully_supported"),
        ("Respostas que tratam da pergunta", "useful"),
    ]
    rows = [(name, show(final, key), show(test, key)) for name, key in questions]
    head = ["Medida", f"{final['questions']} inéditas", f"{test['questions']} de teste"]
    tried = [
        (
            limit.replace(".", ","),
            r["refused_no_evidence"].replace("/", " de "),
            r["refused_out_of_scope"].replace("/", " de "),
            r["refused_by_mistake"].replace("/", " de "),
        )
        for limit, r in limits.items()
    ]
    limit_head = ["Relevância mínima", "Sem relato", "Fora dos comentários", "Por engano"]
    return f"""<h2>6. Medida das respostas</h2>
<p>A medida principal usa {final["questions"]} perguntas que só foram abertas depois que o sistema
ficou pronto. Nas {test["questions"]} de teste, eu tinha visto como o sistema lia as perguntas antes
de corrigir uma instrução, então elas servem só de comparação.</p>
{table(head, rows, "num")}
<p class="caption">O Gemma conferiu cada frase contra os comentários que ela cita. Nas
perguntas inéditas, {final["unsupported"]} de {final["statements"]} frases ficou sem apoio nenhum.
</p>
<h3>Quando recusar</h3>
<p>O sistema recusa em três casos: a pergunta foge do que um comentário conta, a busca não acha nada
relevante, ou o que ela acha não basta. Escolhi a relevância mínima só com as perguntas de
ajuste. De 0 a 0,05 o resultado é igual, e fiquei com 0,02:</p>
{table(limit_head, tried, "num")}
<p>A pergunta de ajuste que o sistema respondeu sem ser esperado foi sobre agendar a entrega. Um
cliente fala mesmo disso, e a resposta cita esse comentário.</p>"""


def examples() -> str:
    records = {r["id"]: r for r in report("answers")["answers"]}
    reasons = {
        "out_of_scope": "Recusou: os comentários não respondem a essa pergunta.",
        "no_reports": "Recusou: não encontrou comentários sobre o assunto.",
        "not_enough": "Recusou: encontrou poucos comentários, e eles não bastam.",
    }
    parts = []
    for code in EXAMPLES:
        record = records[code]
        if record["refusal"]:
            body = f"<p>{reasons[record['refusal']]}</p>"
        else:
            lines = "".join(
                f"<li>{escape((s['count'] + ' ' + s['text']).strip())} "
                f"{''.join(f'[{n}]' for n in s['evidence'])}</li>"
                for s in record["statements"]
            )
            body = f"<ul>{lines}</ul>"
        parts.append(f'<div class="example"><p><b>{escape(record["question"])}</b></p>{body}</div>')
    return f"""<h2>7. Exemplos de respostas</h2>
<p>São respostas gravadas na medida, sem retoque. Os números entre colchetes apontam para os
comentários, que a tela mostra logo abaixo.</p>{"".join(parts)}"""


def findings() -> str:
    data = report("management")
    low, late, timing = data["low_scores"], data["late_reviews"], data["not_received_timing"]
    delivery = [
        (DELIVERY[code], thousands(late[code]["reviews"]), decimal(late[code]["mean_score"], 2))
        for code in ("on_time", "late", "not_delivered")
    ]
    categories = [
        (
            TOPICS[topic].label,
            CATEGORIES.get(c["category"]) or category_name(c["category"]),
            percent(c["share"]),
            percent(found["average"]),
            thousands(c["comments"]),
        )
        for topic, found in data["categories"].items()
        for c in found["above_average"]
    ]
    states = [
        (s["state"], percent(s["share"]), thousands(s["comments"]), thousands(s["total"]))
        for s in data["late_by_state"][:7]
    ]
    before = timing["late"]["comments"] - timing["late"]["after_delivery"]
    return f"""<h2>8. O que os clientes contam</h2>
<p>Os números abaixo mostram o que aparece junto. Eles não provam causa.</p>
<h3>Entrega</h3>
{table(["Situação da entrega", "Avaliações", "Nota média"], delivery, "num")}
<p>O atraso anda junto com nota baixa. Mas {percent(low["on_time"], 0)} das notas 1 e 2 são de
pedidos entregues no prazo, então a entrega sozinha não resolve tudo.</p>
<p>Nos pedidos atrasados, {thousands(before)} de {thousands(timing["late"]["comments"])} comentários
de “não recebi” foram escritos antes de o produto chegar. Eles servem de alerta. Já nos pedidos
registrados como entregues no prazo, {thousands(timing["on_time"]["after_delivery"])} comentários
dizem “não recebi” depois da data de entrega. Desses,
{thousands(timing["on_time"]["after_delivery_several_items"])} são de pedidos com mais de um item,
e parte pode ser entrega incompleta.</p>
<h3>Categorias acima da média</h3>
{table(["Tema", "Categoria", "Na categoria", "Média", "Comentários"], categories, "num two")}
<p class="caption">Só entram diferenças que continuam claras depois da correção para muitas
comparações (Benjamini-Hochberg).</p>
<h3>Estados com mais atraso</h3>
{table(["Estado", "Com atraso", "Atrasadas", "Avaliações"], states, "num")}"""


def recommendations() -> str:
    data = report("management")
    timing, low = data["not_received_timing"], data["low_scores"]
    rio = next(s for s in data["late_by_state"] if s["state"] == "RJ")
    return f"""<h2>9. Recomendações, na ordem</h2>
<ol>
<li><b>Atendimento: agir no “não recebi” de pedido atrasado.</b> O comentário costuma chegar antes
do produto. Abrir um chamado no mesmo dia dá tempo de avisar o cliente. Para acompanhar: nota média
dos pedidos atrasados, hoje em {decimal(data["late_reviews"]["late"]["mean_score"], 2)}.</li>
<li><b>Logística: cobrar prova de entrega.</b> São
{thousands(timing["on_time"]["after_delivery"])} comentários que negam uma entrega já registrada.
Vale começar por uma amostra, separando os pedidos com mais de um item.</li>
<li><b>Logística: rever as rotas do Rio de Janeiro.</b> O estado tem {percent(rio["share"])} das
avaliações com atraso e soma {thousands(rio["comments"])} casos. Alagoas e Maranhão têm taxa maior,
mas muito menos pedidos.</li>
<li><b>Compras: conferir peças de móveis de escritório antes do envio.</b> É a categoria com mais
relatos de defeito e de pedido incompleto.</li>
<li><b>Atendimento: dar prazo e manter o cliente informado.</b> O tema aparece em
{percent(low["service_topic"])} dos comentários de nota 1 e 2. Em
{percent(low["service_with_other_topic"], 0)} das vezes ele vem junto de outro problema. Como esse
tema é o que o sistema mais erra, leia o número como ordem de grandeza.</li>
</ol>"""


def limits() -> str:
    return f"""<h2>10. Limites e próximos passos</h2>
<ul>
<li>Os comentários são de 2016 a 2018 e falam de uma só empresa.</li>
<li>Os rótulos dos temas e as notas das buscas e das respostas foram feitos por IA. Ainda falta a
revisão de pessoas.</li>
<li>O recall da busca considera só os comentários que alguma das buscas trouxe. Pode haver outros
úteis que ninguém viu.</li>
<li>As perguntas inéditas são poucas. Por isso os intervalos são largos.</li>
<li>Se a lista de temas mudar, é preciso marcar toda a base outra vez, o que levou cerca de uma hora
aqui.</li>
</ul>
<p>O próximo passo seria testar com gestores de verdade e medir se eles decidem mais rápido.</p>
<h2>11. Como reproduzir</h2>
<p>O código e os passos estão em {REPOSITORY}. Cada número deste relatório vem de um arquivo da
pasta <code>reports/</code>, gerado por <code>voc evaluate</code> e <code>voc analyze</code>.</p>"""


SECTIONS = (
    summary,
    knowledge_base,
    architecture,
    search,
    topics,
    answers,
    examples,
    findings,
    recommendations,
    limits,
)


def build() -> Path:
    path = HERE / "relatorio.html"
    path.write_text(
        '<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8">'
        "<title>Voz do cliente: relatório técnico</title>"
        '<link rel="stylesheet" href="report.css"></head><body><h1>Voz do cliente</h1>'
        '<p class="meta">Relatório técnico · Tech Challenge, fase 4 · FIAP Pós-Tech AI Scientist'
        "<br>Kevin Barreto da Silva · RM374637</p>"
        f"{''.join(section() for section in SECTIONS)}</body></html>",
        encoding="utf-8",
        newline="\n",
    )
    return path


if __name__ == "__main__":
    print(build())
