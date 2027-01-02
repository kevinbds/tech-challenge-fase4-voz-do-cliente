"""Gera docs/relatorio.html com os números de reports/. Depois, build_pdf.py faz o PDF."""

import json
from html import escape
from pathlib import Path

from build_slides import counted, decimal, heavy_sellers, report, table
from charts import bars

from voice_of_customer import paths
from voice_of_customer.assistant.answer import REFUSALS
from voice_of_customer.formatting import DELIVERY, category_label, percent, thousands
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
EXAMPLES = ("f08", "x06", "n10", "o08")


def with_interval(value: dict, places: int = 3) -> str:
    low, high = decimal(value["low"], places), decimal(value["high"], places)
    return f"{decimal(value['mean'], places)} [{low}; {high}]"


def percent_interval(value: dict) -> str:
    return f"{percent(value['mean'])} [{percent(value['low'])}; {percent(value['high'])}]"


def best_recall() -> tuple[int, int, float]:
    """Menor e maior número de comentários úteis por pergunta, e o recall máximo com 10 vagas."""
    questions = json.loads(paths.QUESTIONS.read_text(encoding="utf-8"))
    grades = json.loads(paths.JUDGMENTS.read_text(encoding="utf-8"))
    useful = [
        sum(grade > 0 for grade in grades[q["id"]].values())
        for q in questions
        if q["split"] == "test" and q["id"] in grades
    ]
    return min(useful), max(useful), sum(min(10, n) / n for n in useful) / len(useful)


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
citados. O sistema recusou {counted(final["refused_no_evidence"])} perguntas sem relato
na base e {counted(final["refused_out_of_scope"])} perguntas que fogem do que um comentário pode
contar. O ponto fraco é ler os filtros: acertou {counted(final["filters_ok"])} perguntas que pediam
algum.</p>"""


def knowledge_base() -> str:
    base = report("knowledge_base")
    rows = [
        ("Linhas na fonte", thousands(base["source_rows"])),
        ("Avaliações únicas", thousands(base["unique_reviews"])),
        ("Documentos na base", thousands(base["documents"])),
        ("Textos distintos", thousands(base["distinct_texts"])),
    ]
    return f"""<h2>2. Base de conhecimento</h2>
<p>Os dados são as avaliações públicas da Olist, de compras feitas entre setembro de 2016 e outubro
de 2018. Usei cinco tabelas: avaliações, pedidos, clientes, itens e produtos. Elas dão a data da
compra, a situação da entrega, o estado do cliente, o vendedor e a categoria. Pagamentos,
localização e o cadastro de vendedores ficaram de fora, porque não ajudam a entender um
comentário.</p>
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
            "Diz se a pergunta pede relato, contagem ou se foge dos comentários. Também separa "
            "os filtros e reescreve o assunto em poucas palavras.",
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
            "Lê pergunta e comentário juntos (cross-encoder) e reordena os 50 primeiros.",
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
    found = report("search")["test"]
    bge, minilm = (decimal(found[n]["ndcg"]["mean"], 3) for n in ("bge-m3", "minilm"))
    choices = [
        (
            "BGE-M3 nos embeddings",
            f"Entende português e ordenou melhor que o MiniLM, usado na aula: nDCG de {bge} contra "
            f"{minilm}. Não testei um modelo só de português, como o BERTimbau.",
        ),
        (
            "ChromaDB",
            "Guarda os vetores em disco, roda sem servidor e filtra pelos dados do pedido na "
            "própria busca. Compara os textos pelo cosseno, com índice HNSW.",
        ),
        (
            "BM25 junto com embeddings",
            "Um acha o termo exato, como “cartucho”. O outro acha a mesma ideia em outras "
            "palavras. Na junção por RRF, usei o valor mais comum, k = 60.",
        ),
        (
            "Qwen 3.5 9B na resposta",
            "Cabe na placa com os outros modelos e devolve a resposta em um formato fixo. Não "
            "comparei com outro modelo. Uso temperatura 0 e semente fixa, para variar pouco.",
        ),
        (
            "Gemma 4 12B nas notas",
            "É de outra família. Assim, o Qwen não dá nota a si mesmo.",
        ),
        (
            "50 candidatos e 12 comentários",
            "Foram escolhas minhas, sem teste. Com 50, a reordenação é rápida. Doze textos curtos "
            "o gestor consegue ler. A busca foi medida com os 10 primeiros.",
        ),
    ]
    return f"""<h2>3. Arquitetura</h2>
<p>Tudo roda no próprio computador, em uma placa de 16 GB. Não há serviço pago nem envio de dados
para fora.</p>
{table(["Parte", "Tecnologia", "O que faz"], rows)}
<h3>O que o modelo recebe</h3>
<p>Este é o começo do texto enviado na pergunta “O que os clientes de móveis para escritório com
nota baixa dizem da cadeira?”. A instrução completa está em <code>assistant/answer.py</code>.</p>
<div class="example"><p>Todos os comentários abaixo são de pedidos com: nota 1 ou 2; categoria
Móveis escritório.<br>[1] (nota 1) Faltando produto. Veio faltando uma cadeira<br>[...]<br>
[3] (nota 1) A cadeira tem uma das pernas menor que as outras.</p></div>
<h3>Por que cada escolha</h3>
{table(["Escolha", "Motivo"], choices)}
<h3>O que vi na fase e deixei de fora</h3>
<ul>
<li><b>LangChain e LangGraph.</b> O caminho é curto e fixo. Com funções simples em Python, eu
controlo e testo cada etapa.</li>
<li><b>RAGAS.</b> Medi as mesmas ideias com código próprio: apoio nos comentários
(fidelidade), resposta que trata da pergunta (relevância), precisão e recall da busca.</li>
<li><b>Divisão com sobreposição.</b> O maior comentário tem 48 palavras. Não há o que dividir.</li>
<li><b>Memória de conversa.</b> Cada pergunta é respondida sozinha, então não guardei a
conversa.</li>
<li><b>BERTopic e LDA.</b> Testei um agrupamento parecido com o BERTopic, e ele ficou em último
(seção 5). O LDA eu não testei.</li>
</ul>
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
    inside = data["inside_filters"]["hybrid_rerank_unfiltered"]
    check = data["judge_check"]
    limits = report("limits")
    minimum = str(limits["chosen"])
    without, chosen = limits["without_rewrite"], limits["limits"][minimum]
    fewest, most, ceiling = best_recall()
    return f"""<h2>4. Medida da busca</h2>
<p>Comparei sete formas de buscar com as mesmas 25 perguntas de teste. Um segundo modelo, o Gemma 4
12B, deu nota a {thousands(data["pairs"])} pares de pergunta e comentário, contando os das perguntas
de ajuste. Antes disso, uma amostra
de {check["pairs"]} pares recebeu notas de outra IA, e {percent(check["same"], 0)} bateram com as do
Gemma. Descontando o que bateria por sorte, a concordância é {decimal(check["kappa"], 2)}, e o
máximo é 1 (kappa). Aqui a busca recebe os filtros certos. A leitura dos filtros é medida na seção
6.</p>
{table(["Busca", "Precisão@10", "Recall@10", "nDCG@10"], rows, "num")}
<p class="caption">Precisão@10 é a parte útil entre os 10 primeiros. Recall@10 é a parte dos
comentários úteis conhecidos que apareceu entre os 10. nDCG@10 também dá valor à ordem. Entre
colchetes, intervalo de 95%. O recall parece baixo porque cada pergunta tem de {fewest} a {most}
comentários úteis e só 10 vagas. O máximo possível seria {decimal(ceiling, 2)}.</p>
<p>Juntar as buscas e reordenar foi melhor que usar só palavras ou só significado. O ganho da
reordenação sobre a simples junção é menor e pode ser acaso. O da simples junção sobre o BGE-M3
sozinho também. A pergunta reescrita não melhorou a
ordem. Nas perguntas de ajuste deu quase igual, e no teste ficou um pouco abaixo (diferença
de {with_interval(difference)} no nDCG, que pode ser acaso).</p>
<p>Ela entrou por outro motivo: sem ela, o reordenador dava relevância quase zero a comentários
certos, e o sistema recusa quando essa nota fica abaixo de um mínimo. Nas perguntas de ajuste, sem a
reescrita ele recusa por engano {counted(without[minimum]["refused_by_mistake"])}. Com ela,
{counted(chosen["refused_by_mistake"])}. Depois de fechar o sistema, testei também sem a reescrita e
sem a nota mínima, e o resultado foi {counted(without["0.0"]["refused_by_mistake"])}. Ou seja, tirar
as duas daria um sistema mais simples. Não mudei porque as medidas finais já estavam feitas. É o que
eu testaria primeiro na próxima versão.</p>
<p>Os dados do pedido têm efeito claro. Nas 7 perguntas de teste com filtro, a precisão cai de
{decimal(filtered["hybrid_rerank"]["precision"]["mean"], 3)} para
{decimal(filtered["hybrid_rerank_unfiltered"]["precision"]["mean"], 3)} quando os filtros saem.
Parte dessa queda vem da regra: comentário de outro estado ou categoria conta como erro, mesmo que
fale do assunto. A comparação é na versão sem reescrita. A que está em uso, com filtros, fez
{decimal(filtered["hybrid_rerank_rewrite"]["precision"]["mean"], 3)}. Sem filtro, só
{percent(inside, 0)} do que a busca traz é do grupo pedido, porque o cliente quase nunca escreve o
estado ou a categoria.</p>"""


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
    head = ["Tema", "Precisão", "Recall", "Na amostra, rótulos", "Na amostra, sistema"]
    f1 = [
        2 * t["precision"] * t["recall"] / (t["precision"] + t["recall"])
        for t in data["llm_by_topic"]
    ]
    return f"""<h2>5. Medida dos temas</h2>
<p>Um assistente de IA rotulou 400 comentários, metade para ajuste e metade para teste. Quatro
formas de marcar
temas foram comparadas nos mesmos {data["test_size"]} comentários de teste:</p>
<ul>
<li><b>Agrupamento automático.</b> K-means com 60 grupos sobre os embeddings. Cada grupo recebe os
temas mais comuns nos exemplos dele.</li>
<li><b>Lista de palavras-chave.</b> Expressões escritas à mão, como “atras” e “não recebi”.</li>
<li><b>Classificador treinado.</b> Regressão logística sobre os embeddings.</li>
<li><b>Modelo de linguagem.</b> O Qwen lê o comentário com a lista de temas e as regras, sem
exemplos resolvidos (zero-shot).</li>
</ul>
{bars(rows, "F1 de cada forma de marcar temas")}
<p class="caption">F1 junta precisão e recall, e 1 é perfeito. O valor é a média dos nove temas
(macro-F1), sem o “outro”. Com ele, o do Qwen seria {decimal(sum(f1) / len(f1), 2)}. Em
{percent(data["methods"]["llm"]["all_equal"]["mean"], 0)} dos comentários, ele acertou todos os
temas de uma vez. O valor é o da amostra, que tem mais
comentários de nota baixa do que a base. O traço é o intervalo de 95%.</p>
{table(head, detail, "num")}
<p class="caption">As duas últimas colunas servem para comparar o sistema com os rótulos. Elas não
são a frequência da base, que está na seção 8: a amostra foi sorteada entre textos distintos, e
elogios curtos e repetidos, como “muito bom”, contam uma vez só.</p>
<p>As duas últimas colunas são próximas em quase todos os temas, e isso importa mais para a contagem
do que acertar cada comentário. O tema de atendimento é o que mais erra: parte do que ele marca não
é sobre atendimento. Por isso, a porcentagem dele tende a sair um pouco alta. O tema “outro” tem
poucos exemplos e serve só para o que sobra.</p>"""


def answers() -> str:
    data = report("answers")
    final, test = data["summary"]["final"], data["summary"]["test"]
    limits = report("limits")["limits"]
    challenge = report("challenge")
    hard, counting = report("hard")["summary"]["hard"], report("hard")["summary"]["counting"]

    def show(part: dict, key: str) -> str:
        value = part[key]
        if "hits" in value:
            low, high = percent(value["low"], 0), percent(value["high"], 0)
            return f"{counted(value)} [{low}; {high}]"
        return percent_interval(value)

    questions = [
        ("Entendeu o tipo da pergunta", "kind_ok"),
        ("Leu os filtros, quando a pergunta pedia", "filters_ok"),
        ("Criou filtro que ninguém pediu", "filters_invented"),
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
            counted(r["refused_no_evidence"]),
            counted(r["refused_out_of_scope"]),
            counted(r["refused_by_mistake"]),
        )
        for limit, r in limits.items()
    ]
    limit_head = ["Relevância mínima", "Sem relato", "Fora dos comentários", "Por engano"]
    return f"""<h2>6. Medida das respostas</h2>
<p>A medida principal usa {final["questions"]} perguntas que só foram abertas depois que o sistema
ficou pronto. Quem escreveu foi outra IA, que não leu o código nem as outras perguntas. Algumas
repetem assuntos das outras perguntas, com texto novo. Nas {test["questions"]} de teste, corrigi uma
instrução depois de ver como o sistema lia as perguntas. Por isso, elas servem só de comparação.</p>
{table(head, rows, "num")}
<p class="caption">O Gemma conferiu cada frase contra os comentários que ela cita. Nas
perguntas inéditas, {final["unsupported"]} de {final["statements"]} frases ficou sem apoio nenhum.
Entre colchetes, intervalo de 95%. Com tão poucas perguntas, ele é largo.
</p>
<h3>Onde o sistema erra nos filtros</h3>
<p>Um exemplo é “Quais temas aparecem nas avaliações de pedidos entregues com atraso?”. O sistema
não marcou o filtro de atraso e contou a base toda. O gestor percebe porque o filtro aparece vazio
na tela. Basta marcar “Com atraso” e refazer. Em duas perguntas sobre elogios, o gabarito pedia nota
4 ou 5, mas a instrução do sistema não trata elogio como filtro. Contei as duas como erro.</p>
<h3>Perguntas do enunciado e tempo</h3>
<p>Rodei também as {len(challenge["answers"])} perguntas citadas no enunciado, palavra por palavra.
O sistema respondeu a todas, e a resposta típica levou {decimal(challenge["median_seconds"])}
segundos. Elas não têm gabarito, então ficam fora das medidas. Duas saíram genéricas demais: a de
“determinadas categorias” não separou nenhuma categoria, e a de “experiências de entrega
insatisfatórias” contou a base toda. Estão em <code>reports/challenge.json</code>.</p>
<h3>Perguntas que a contagem não responde</h3>
<p>Depois das medidas, tentei derrubar o sistema. O ponto mais fraco foi a contagem. Ela só conhece
os temas da lista. Não compara dois estados, não calcula nota média e não conta frete caro. Nesses
casos, o sistema mostrava a lista geral de temas, sem dizer que aquilo não era a resposta.</p>
<p>Corrigi com duas regras, que não mudam as respostas medidas. Pergunta sobre um ano fora da base é
recusada. E, quando o modelo diz que os exemplos não respondem, a tela mostra um aviso junto da
contagem. Repeti {hard["total"]} perguntas que enganavam o sistema: ele recusou {hard["refused"]} e
avisou nas outras {hard["warned"]}. Isso confere a correção, mas não serve de nota, porque foram
elas que mostraram o problema. Nas {counting["total"]} perguntas de contagem dos testes, o aviso
apareceu à toa em {counting["warned"]}. Os resultados estão em <code>reports/hard.json</code>.</p>
<h3>Quando recusar</h3>
<p>O sistema recusa em três casos: a pergunta foge do que um comentário conta, a busca não acha nada
relevante, ou o que ela acha não basta. Escolhi a relevância mínima só com as perguntas de
ajuste. De 0 a 0,05 o resultado é igual, e fiquei com 0,02:</p>
{table(limit_head, tried, "num")}
<p>Uma pergunta de ajuste devia ser recusada, mas o sistema respondeu. Era sobre agendar a entrega.
Um cliente fala mesmo disso, e a resposta cita esse comentário.</p>"""


def examples() -> str:
    records = {r["id"]: r for r in report("answers")["answers"]}
    parts = []
    for code in EXAMPLES:
        record = records[code]
        if record["refusal"]:
            body = f"<p>{REFUSALS[record['refusal']]}</p>"
        else:
            lines = "".join(
                f"<li>{escape((s['count'] + ' ' + s['text']).strip())} "
                f"{''.join(f'[{n}]' for n in s['evidence'])}</li>"
                for s in record["statements"]
            )
            body = f"<ul>{lines}</ul>"
        parts.append(f'<div class="example"><p><b>{escape(record["question"])}</b></p>{body}</div>')
    return f"""<h2>7. Exemplos de respostas</h2>
<p>São respostas gravadas durante os testes, sem retoque. Os números entre colchetes apontam para os
comentários, que a tela mostra logo abaixo.</p>{"".join(parts)}"""


def findings() -> str:
    data = report("management")
    low, scores, timing = (
        data["low_scores"],
        data["scores_by_delivery"],
        data["not_received_timing"],
    )
    peak = data["late_peak"]
    sellers = [
        (
            category_label(category),
            TOPICS[s["topic"]].label,
            f"{s['comments']} de {s['total']}",
            percent(s["share"]),
            percent(s["others"]),
        )
        for category, s in sorted(
            heavy_sellers(data).items(), key=lambda item: -item[1]["share"] / item[1]["others"]
        )
    ]
    chairs = next(
        row
        for row in data["categories"]["defect_or_quality"]["above_average"]
        if row["category"] == "moveis_escritorio"
    )
    top_chairs = chairs["top_seller"]["comments"] / chairs["top_seller"]["total"]
    topics_found = {t["topic"]: t for t in data["topics"]}
    themes = [
        (
            t["label"],
            thousands(t["comments"]),
            percent(t["share"]),
            percent(t["adjusted_share"]),
            percent(t["share_of_low_scores"]),
        )
        for t in data["topics"]
    ]
    on_time = low["on_time_topics"]
    same = [scores[f"same_delay_{when}_arrival"] for when in ("before", "after")]
    names = DELIVERY | {
        "late_before_arrival": "Com atraso, avaliou antes de receber",
        "late_after_arrival": "Com atraso, avaliou depois de receber",
    }
    order = ("on_time", "late", "late_before_arrival", "late_after_arrival", "not_delivered")
    delivery = [
        (
            names[code],
            thousands(scores[code]["reviews"]),
            decimal(scores[code]["mean_score"], 2),
            percent(scores[code]["low_scores"], 0),
        )
        for code in order
    ]
    categories = [
        (
            TOPICS[topic].label,
            category_label(c["category"]),
            percent(c["share"]),
            percent(found["average"]),
            thousands(c["comments"]),
        )
        for topic, found in data["categories"].items()
        for c in found["above_average"]
    ]
    states = [
        (s["state"], percent(s["share"]), thousands(s["comments"]), thousands(s["total"]))
        for s in data["late_by_state"][:5]
    ]
    sao_paulo = next(s for s in data["late_by_state"] if s["state"] == "SP")
    return f"""<h2>8. O que os clientes contam</h2>
<p>Os números abaixo mostram o que aparece junto. Eles não provam causa.</p>
<h3>Elogios e problemas</h3>
{table(["Tema", "Comentários", "Na base", "Corrigida", "Nas notas 1 e 2"], themes, "num")}
<p class="caption">Um comentário pode ter mais de um tema. A coluna “corrigida” dá a cada nota o
peso que ela tem entre todas as avaliações, com ou sem texto.</p>
<p>O cliente elogia mais do que reclama. Produto, loja e entrega aparecem quase empatados, cada um
em cerca de 3 de cada 10 comentários. Nas notas 1 e 2, “não recebido” e “atendimento” estão no topo,
com {percent(topics_found["not_received"]["share_of_low_scores"])} e
{percent(topics_found["service_or_refund"]["share_of_low_scores"])}. Como o sistema erra mais em
atendimento, não dá para dizer qual dos dois vem primeiro.</p>
<h3>Entrega</h3>
{table(["Situação da entrega", "Avaliações", "Nota média", "Nota 1 ou 2"], delivery, "num")}
<p>A nota baixa é muito mais comum quando o pedido atrasa. Mesmo assim,
{percent(low["on_time"], 0)} das notas 1 e 2 são de pedidos entregues no prazo, porque eles são a
maioria. Neles, a maior queixa é o atendimento
({percent(on_time["service_or_refund"]["share"], 0)}), seguido de pedido incompleto
({percent(on_time["incomplete_order"]["share"], 0)}), defeito
({percent(on_time["defect_or_quality"]["share"], 0)}) e produto errado
({percent(on_time["wrong_item"]["share"], 0)}). A entrega sozinha não resolve tudo.</p>
<p>Nos pedidos atrasados, a pesquisa de avaliação costuma sair antes de o produto chegar. Quem
responde nessa hora dá nota bem menor. Não é só porque esperou mais: com os mesmos 4 ou 5 dias de
atraso, a nota média é {decimal(same[0]["mean_score"], 2)} antes de receber e
{decimal(same[1]["mean_score"], 2)} depois. Dos {thousands(timing["late"]["comments"])} comentários
de “não recebi” nesses pedidos, {thousands(timing["late"]["after_deadline"])} foram escritos com o
prazo já vencido. A loja já podia saber do atraso.</p>
<p>Já nos pedidos registrados como entregues no prazo,
{thousands(timing["on_time"]["after_delivery"])} comentários falam em “não recebi” depois da
entrega. Desses, {thousands(timing["on_time"]["after_delivery_several_items"])} são de pedidos com
mais de um item, e o cliente pode ter recebido só uma parte. Outros falam de outro pedido ou de ter
que buscar nos Correios. Por isso o número é um teto.</p>
<h3>Categorias acima da média</h3>
{table(["Tema", "Categoria", "Na categoria", "Média", "Comentários"], categories, "num two")}
<p class="caption">Só entram categorias com 300 comentários ou mais. Tirei as diferenças que podem
ser sorte, com o método de Benjamini-Hochberg. Esse teste não leva em conta que um só vendedor pode
pesar muito, e por isso olhei os vendedores à parte.</p>
<h3>Quando o problema é de um vendedor</h3>
<p>Em cada linha da tabela acima, comparei o vendedor com mais comentários com os outros da mesma
categoria. Em quatro casos, a taxa dele é pelo menos o dobro:</p>
{table(["Categoria", "Tema", "Casos do vendedor", "Taxa dele", "Outros"], sellers, "num two")}
<p>Em móveis de escritório é diferente. O maior vendedor tem {percent(top_chairs)} de defeito, e os
outros, {percent(chairs["without_top_seller"]["share"])}. A diferença pode ser acaso, então ali o
problema é da categoria inteira.</p>
<h3>Estados com mais atraso</h3>
{table(["Estado", "Com atraso", "Atrasadas", "Avaliações"], states, "num")}
<p>Só entram estados com 300 avaliações ou mais. São Paulo fica fora pela taxa baixa, de
{percent(sao_paulo["share"])}, mas tem o maior número de atrasos:
{thousands(sao_paulo["comments"])}. No Rio, o atraso se concentrou em alguns meses. Nas compras de
novembro de 2017 a março de 2018, {percent(peak["rio_in_peak"]["share"])} das entregas atrasaram,
contra {percent(peak["others_in_peak"]["share"])} no resto do país. Nos outros meses, foram
{percent(peak["rio_outside"]["share"])} e {percent(peak["others_outside"]["share"])}. Esse pico só
aparece uma vez na base. De janeiro a março de 2017, o Rio teve
{percent(peak["rio_summer_before"]["share"])} de atraso, e o resto do país,
{percent(peak["others_summer_before"]["share"])}.</p>"""


def recommendations() -> str:
    data = report("management")
    timing, low, peak = data["not_received_timing"], data["low_scores"], data["late_peak"]
    scores = data["scores_by_delivery"]
    return f"""<h2>9. Recomendações, na ordem</h2>
<p>Comecei pelo que é mais simples de fazer e atinge mais gente.</p>
<ol>
<li><b>Atendimento: avisar o cliente no dia em que o prazo vence.</b> E pedir a avaliação depois que
o produto chegar. Se ele não chegar, perguntar mesmo assim, alguns dias depois, para ouvir quem teve
o pior problema. A meta é avisar cedo, e não só subir a nota. Nos pedidos
atrasados, {thousands(scores["late_before_arrival"]["reviews"])} de
{thousands(scores["late"]["reviews"])} avaliações foram escritas antes da chegada. Para acompanhar:
porcentagem dos clientes avisados no dia.</li>
<li><b>Gestão de vendedores: pedir um plano a quatro vendedores.</b> São os de relógios,
eletrodomésticos, decoração e ferramentas de jardim, com pelo menos o dobro de queixas dos outros da
categoria. Em móveis de escritório, rever a categoria toda. Para acompanhar: taxa
desses casos por vendedor.</li>
<li><b>Logística: conferir as entregas que o cliente diz não ter recebido.</b> São até
{thousands(timing["on_time"]["after_delivery"])} comentários em pedidos
entregues no prazo. Vale começar por uma amostra, com a
prova de entrega da transportadora. Para acompanhar: porcentagem dos casos confirmados.</li>
<li><b>Atendimento: dar prazo de resposta e manter o cliente informado.</b> O tema aparece em
{percent(low["service_topic"])} dos comentários de nota 1 e 2. Em
{percent(low["service_with_other_topic"], 0)} das vezes ele vem junto de outro problema. O número é
aproximado, porque esse é o tema que o sistema mais erra. Para acompanhar: dias até a resposta.</li>
<li><b>Logística: descobrir o que travou as entregas entre novembro de 2017 e março de 2018.</b> O
Rio de Janeiro vem primeiro, porque foi o estado com mais pedidos atrasados nesses meses:
{thousands(peak["rio_in_peak"]["comments"])}. Para acompanhar: taxa de atraso por mês, com alerta
quando ela sobe.</li>
</ol>"""


def limits() -> str:
    return f"""<h2>10. Limites e próximos passos</h2>
<ul>
<li>Os comentários são de 2016 a 2018 e falam de uma só empresa.</li>
<li>Os rótulos dos temas e as notas das buscas e das respostas foram feitos por IA. Ninguém revisou
ainda.</li>
<li>O sistema só conta os temas da lista. Ele não compara grupos nem períodos. Se a lista mudar, é
preciso marcar toda a base outra vez, o que levou cerca de uma hora aqui.</li>
<li>O filtro vai só até o estado. Uma pergunta sobre Curitiba usa o Paraná inteiro. Região, como
“Nordeste”, e categoria que não existe podem ser lidas errado.</li>
<li>Os 12 comentários podem mostrar só um lado do assunto. Por isso a resposta não traz
quantidades.</li>
<li>O recall só considera comentários que alguma busca trouxe. Pode haver outros úteis.</li>
<li>O avaliador também erra. Em uma resposta sobre a greve dos Correios, o sistema disse que a loja
foi avisada do atraso, quando foi o cliente que ligou e recebeu a notícia. O Gemma deu nota máxima à
frase.</li>
<li>Alguns comentários trazem telefone do cliente. Por isso tudo roda no computador, e o repositório
não leva os textos. Em uso real, eu esconderia esses dados antes de montar o índice, como pede a
LGPD.</li>
</ul>
<p>O próximo passo seria testar com gestores de verdade e medir se eles decidem mais rápido.</p>
<h2>11. Como reproduzir</h2>
<p>O código e os passos estão em {REPOSITORY}. Os
resultados das medidas vêm da pasta <code>reports/</code>, gerada por <code>voc evaluate</code> e
<code>voc analyze</code>.</p>"""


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
