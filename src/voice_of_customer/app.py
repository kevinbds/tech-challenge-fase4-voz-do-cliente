"""Tela do assistente. Abra com: voc app"""

from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from voice_of_customer.assistant.answer import Answer
from voice_of_customer.assistant.load import MissingStep, load_assistant
from voice_of_customer.assistant.question import DELIVERY, STATES
from voice_of_customer.filters import NO_FILTERS, Filters
from voice_of_customer.formatting import DELIVERY as DELIVERY_NAMES
from voice_of_customer.formatting import category_label, percent, thousands
from voice_of_customer.llm import ModelError
from voice_of_customer.topics.taxonomy import TOPICS

EXAMPLES = [
    "Quais são os principais problemas relatados pelos clientes?",
    "O que os clientes relatam sobre problemas relacionados à entrega?",
    "O que os clientes mais elogiam na categoria de beleza e saúde?",
    "Qual foi o lucro da empresa em 2018?",
]
FIRST_DAY, LAST_DAY = date(2016, 9, 1), date(2018, 10, 31)
STYLE = """<style>
.block-container {max-width: 1140px; margin: 0 auto 0 1rem; align-self: flex-start;
  padding-top: 2.5rem;}
.block-container button p {white-space: normal; text-align: left;}
[class*="st-key-evidence-"] {border-left: 3px solid #c9d3df; padding-left: 1rem; gap: .25rem;}
[class*="st-key-evidence-"] [data-testid="stText"] {font-family: inherit; white-space: pre-wrap;}
[data-testid="InputInstructions"] {display: none;}
</style>"""


@st.cache_resource(show_spinner="Abrindo a base e os modelos...")
def get_assistant():
    return load_assistant()


def set_filters(filters: Filters) -> None:
    state = st.session_state
    state.scores = list(filters.scores)
    state.delivery = list(filters.delivery_status)
    state.categories = list(filters.categories)
    state.states = list(filters.states)
    state.start = min(max(filters.purchased_from or FIRST_DAY, FIRST_DAY), LAST_DAY)
    state.end = min(max(filters.purchased_to or LAST_DAY, FIRST_DAY), LAST_DAY)


def get_filters() -> Filters:
    state = st.session_state
    return Filters(
        scores=tuple(state.scores),
        delivery_status=tuple(state.delivery),
        categories=tuple(state.categories),
        states=tuple(state.states),
        purchased_from=state.start if state.start > FIRST_DAY else None,
        purchased_to=state.end if state.end < LAST_DAY else None,
    )


def request(question: str, use_screen_filters: bool = False) -> None:
    st.session_state.question = question
    st.session_state.pending = (question, get_filters() if use_screen_filters else None)


def show_sidebar(categories: list[str]) -> None:
    with st.sidebar:
        st.header("Filtros")
        st.caption("A pergunta preenche os filtros. Você pode mudar e refazer a busca.")
        everything = {"placeholder": "Tudo"}
        st.multiselect("Nota", range(1, 6), key="scores", **everything)
        st.multiselect(
            "Entrega", DELIVERY, key="delivery", format_func=DELIVERY_NAMES.get, **everything
        )
        st.multiselect(
            "Categoria", categories, key="categories", format_func=category_label, **everything
        )
        st.multiselect("Estado", STATES, key="states", **everything)
        period = {"min_value": FIRST_DAY, "max_value": LAST_DAY, "format": "DD/MM/YYYY"}
        st.date_input("Compra a partir de", key="start", **period)
        st.date_input("Compra até", key="end", **period)
        st.button(
            "Refazer com estes filtros",
            on_click=lambda: request(st.session_state.question, use_screen_filters=True),
            disabled=not st.session_state.get("question", "").strip(),
            width="stretch",
        )


def show_frequency(answer: Answer) -> None:
    table = answer.frequency.assign(
        name=[TOPICS[code].label for code in answer.frequency["topic"]],
        label=[percent(v) for v in answer.frequency["share"]],
        adjusted=[percent(v) for v in answer.frequency["adjusted_share"]],
    )
    names = alt.Axis(labelLimit=320, labelFontSize=14, labelOverlap=False)
    bars = alt.Chart(table).encode(
        x=alt.X("share:Q", axis=None),
        y=alt.Y(
            "name:N",
            sort=None,
            title=None,
            axis=names,
        ),
        tooltip=[
            alt.Tooltip("name:N", title="Tema"),
            alt.Tooltip("comments:Q", title="Comentários"),
            alt.Tooltip("label:N", title="Parte dos comentários"),
            alt.Tooltip("adjusted:N", title="Corrigido por nota"),
        ],
    )
    st.altair_chart(
        bars.mark_bar(color="#1c5cab", size=18, cornerRadiusEnd=4)
        + bars.mark_text(align="left", dx=6, fontSize=14, color="#191919").encode(text="label:N"),
        width="stretch",
        height=44 * len(table),
    )
    with st.expander("Ver a tabela"):
        columns = {
            "name": "Tema",
            "comments": "Comentários",
            "label": "Parte dos comentários",
            "adjusted": "Corrigido por nota",
        }
        st.dataframe(table[list(columns)].rename(columns=columns), hide_index=True)
        st.caption(
            "Quem está insatisfeito escreve mais. A última coluna dá a cada nota o peso que ela "
            "tem no total de avaliações, com ou sem texto."
        )


def show_evidence(evidence: pd.DataFrame, cited: set[int]) -> None:
    """Marca os que ficaram de fora da resposta. Na recusa, nenhum foi citado e a marca sai."""
    for number, row in evidence.iterrows():
        details = [
            f"nota {row['score']}",
            f"compra em {row['purchase_date']:%d/%m/%Y}",
            category_label(row["category"]),
            row["state"],
            DELIVERY_NAMES[row["delivery_status"]].lower(),
        ]
        ranks = [
            f"{rank:.0f}º na busca por {name}"
            for name, rank in (("palavras", row["word_rank"]), ("significado", row["meaning_rank"]))
            if pd.notna(rank)
        ]
        if pd.notna(row["relevance"]):
            ranks.append(f"relevância {row['relevance']:.2f}".replace(".", ","))
        with st.container(key=f"evidence-{number}"):
            st.markdown(f"**[{number}]** {'(não citado)' if cited and number not in cited else ''}")
            st.text(row["text"])
            st.caption("  \n".join(" · ".join(line) for line in (details, ranks) if line))


def describe_plan(answer: Answer) -> str:
    if answer.plan.kind == "frequency":
        return "Entendi como pergunta de contagem. Contei os temas de cada comentário."
    if answer.plan.kind == "reports":
        return f"Entendi como pedido de relatos. Busquei por “{answer.plan.search}”."
    return "Essa pergunta não é sobre o que os clientes escrevem."


def show_answer(answer: Answer) -> None:
    st.caption(describe_plan(answer))
    if answer.refusal:
        st.warning(answer.text)
    elif answer.warning:
        st.warning(answer.warning)
    for statement in answer.statements:
        references = " ".join(f"**[{n}]**" for n in statement.evidence)
        count = f"**{statement.count}** " if statement.count else ""
        st.markdown(f"- {count}{statement.text} {references}".rstrip())
    if not answer.frequency.empty:
        st.subheader("Temas mais citados")
        st.caption(f"Comentários contados com estes filtros: {thousands(answer.total_comments)}.")
        show_frequency(answer)
    if not answer.evidence.empty:
        st.subheader(
            "Comentários encontrados" if answer.refusal else "Comentários que o sistema leu"
        )
        show_evidence(answer.evidence, {n for s in answer.statements for n in s.evidence})
    if answer.context:
        with st.expander("Ver o texto enviado ao modelo de linguagem"):
            st.text(answer.context)


def main() -> None:
    st.set_page_config("Voz do cliente", layout="wide")
    st.html(STYLE)
    st.title("Voz do cliente")
    try:
        assistant = get_assistant()
    except MissingStep as error:
        st.error(str(error))
        return
    st.caption(
        f"{thousands(len(assistant.documents))} comentários de clientes da Olist, de compras "
        "feitas entre setembro de 2016 e outubro de 2018."
    )
    state = st.session_state
    if "scores" not in state:
        set_filters(NO_FILTERS)
    for column, example in zip(st.columns(2) * 2, EXAMPLES, strict=True):
        column.button(example, on_click=request, args=(example,), type="tertiary")
    with st.form("ask", border=False):
        left, right = st.columns([6, 1], vertical_alignment="bottom")
        typed = left.text_input("Pergunta", key="question", max_chars=500)
        if right.form_submit_button("Perguntar", type="primary", width="stretch") and typed.strip():
            state.pending = (typed.strip(), None)
    if pending := state.pop("pending", None):
        state.pop("answer", None)
        try:
            with st.spinner("Lendo os comentários..."):
                state.answer = assistant.ask(*pending)
            set_filters(state.answer.plan.filters)
        except ModelError as error:
            st.error(str(error))
    show_sidebar(assistant.categories)
    if "answer" in state:
        show_answer(state.answer)


if __name__ == "__main__":
    main()
