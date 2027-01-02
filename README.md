# Voz do cliente

Tech Challenge, fase 4 · FIAP Pós-Tech AI Scientist
Kevin Barreto da Silva · RM374637

O gestor pergunta em português, e o sistema responde com o que os clientes da Olist escreveram. Cada
frase da resposta aponta os comentários que a sustentam. Quando eles não bastam, o sistema avisa e
não responde.

![Tela com os problemas mais citados pelos clientes](docs/telas/frequencia.png)

- [Relatório técnico](docs/relatorio.pdf)
- [Apresentação](docs/apresentacao.pdf)

## O que o sistema responde

| Pergunta | O que acontece |
| --- | --- |
| "O que os clientes relatam sobre a entrega?" | Busca os comentários do assunto e resume, com citações |
| "Quais são os principais problemas?" | Conta os temas em todos os comentários e mostra exemplos |
| "Qual foi o lucro em 2018?" | Recusa: comentário de cliente não fala disso |
| "O que acham de pagar com Pix?" | Recusa: não há comentário sobre o assunto |

As perguntas de contagem têm um caminho próprio porque a busca traz só 12 comentários. Isso mostra o
que dizem sobre um assunto, mas não mede qual problema é o mais comum entre 42 mil.

## Arquitetura

```mermaid
flowchart LR
    P[Pergunta] --> L[Leitura da pergunta<br/>tipo, filtros e assunto]
    L -->|relato| B[Busca por palavras<br/>e por significado]
    L -->|contagem| T[Contagem dos temas<br/>em toda a base]
    L -->|fora dos comentários| R[Recusa]
    B --> O[Junção e reordenação]
    O --> C[Até 12 comentários<br/>numerados]
    T --> C
    C --> G[Resposta escrita<br/>pelo modelo local]
    G --> V[Conferência das citações]
    V --> S[Resposta com provas]
    O -->|nada relevante| R
    V -->|sem apoio| R
```

| Parte | Tecnologia | Código |
| --- | --- | --- |
| Preparação dos dados | pandas | [knowledge_base/](src/voice_of_customer/knowledge_base) |
| Busca por palavras | BM25 (bm25s) | [lexical.py](src/voice_of_customer/retrieval/lexical.py) |
| Busca por significado | BGE-M3 e ChromaDB | [vector.py](src/voice_of_customer/retrieval/vector.py) |
| Junção e reordenação | RRF e BGE Reranker v2-m3 | [hybrid.py](src/voice_of_customer/retrieval/hybrid.py) |
| Leitura da pergunta | Qwen 3.5 9B no Ollama | [question.py](src/voice_of_customer/assistant/question.py) |
| Resposta e recusa | Qwen 3.5 9B no Ollama | [answer.py](src/voice_of_customer/assistant/answer.py) |
| Temas e contagem | Qwen 3.5 9B e pandas | [topics/](src/voice_of_customer/topics) |
| Tela | Streamlit | [app.py](src/voice_of_customer/app.py) |
| Medidas | Gemma 4 12B como avaliador | [evaluation/](src/voice_of_customer/evaluation) |

Tudo roda no próprio computador. Nenhum comentário sai dele.

## Base de conhecimento

Os dados vêm do
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

| Etapa | Avaliações |
| --- | ---: |
| Linhas na fonte | 99.224 |
| Avaliações únicas | 98.410 |
| Sem título nem mensagem | 56.040 |
| Texto sem nenhuma letra ("10", "...") | 232 |
| **Documentos na base** | **42.138** |

- **Uma avaliação é um documento.** Metade dos textos tem até 9 palavras, e o maior tem 48. Dividir
  textos tão curtos separaria o problema do resto da história.
- **A limpeza é pequena.** Espaços e caracteres inválidos são corrigidos. Acentos e negações ficam,
  porque "recebi" e "não recebi" são relatos opostos.
- **Dado ausente não é inventado.** Avaliação sem texto fica fora da busca, mas entra nos totais por
  nota. Produto sem categoria recebe `uncategorized`.
- **Avaliação ligada a mais de um pedido conta uma vez.** São 789 casos, e vale o pedido com a pior
  situação de entrega.
- **Repetidos são marcados, não apagados.** Há 34.947 textos distintos. Todos contam na frequência,
  mas cada texto aparece uma vez só entre as provas.

Cada documento leva nota, data da compra, categoria, estado e situação da entrega. Esses dados
funcionam como filtros, aplicados antes das duas buscas.

## Como a busca funciona

1. O modelo de linguagem lê a pergunta, separa os filtros e reescreve o assunto do jeito que um
   cliente escreveria.
2. A busca por palavras e a busca por significado procuram pela pergunta e pelo texto reescrito.
3. As listas são juntadas pela posição de cada comentário (RRF), porque as notas das duas buscas têm
   escalas diferentes.
4. O reordenador lê pergunta e comentário juntos e ordena os 50 primeiros.
5. Os 12 melhores, sem repetição, vão numerados para o modelo que escreve a resposta.
6. O código confere a resposta. Frase que não cita comentário válido, ou que traz um número que não
   está na pergunta nem nos comentários, é retirada.

## Resultados

### Busca

25 perguntas de teste. Precisão@10 é a parte útil entre os 10 primeiros comentários. Recall@10 é a
parte dos comentários úteis conhecidos que apareceu. nDCG@10 também dá valor à ordem.

| Busca | Precisão@10 | Recall@10 | nDCG@10 |
| --- | ---: | ---: | ---: |
| Palavras (BM25) | 0,656 | 0,286 | 0,605 |
| Significado (MiniLM) | 0,668 | 0,273 | 0,598 |
| Significado (BGE-M3) | 0,764 | 0,329 | 0,723 |
| As duas juntas | 0,812 | 0,362 | 0,774 |
| Juntas e reordenadas | 0,872 | 0,390 | 0,814 |
| **Juntas, reordenadas, com a pergunta reescrita (em uso)** | 0,832 | 0,361 | 0,777 |
| Juntas e reordenadas, sem filtros | 0,716 | 0,320 | 0,661 |

- **Os dados do pedido ajudam muito.** Nas 7 perguntas de teste com filtro, a precisão cai de 0,957
  para 0,400 quando os filtros saem. Comentário de outro estado ou categoria conta como erro. Sem
  filtro, só 43% do que a busca traz é do grupo pedido.
- **A pergunta reescrita não melhorou a ordem.** Ela ficou porque evita recusa por engano: nas
  perguntas de ajuste, foram 2 de 11 sem ela e nenhuma com ela.
- Nesta medida, a busca recebe os filtros certos. A leitura dos filtros é medida em "Respostas".

### Temas

Quatro formas de marcar temas foram comparadas em 200 comentários de teste. O F1 junta acerto e
cobertura, e 1 é perfeito.

| Forma | F1 |
| --- | ---: |
| Agrupamento automático | 0,611 |
| Lista de palavras-chave | 0,664 |
| Classificador treinado | 0,752 |
| **Modelo de linguagem (em uso)** | **0,880** |

### Respostas

As 24 perguntas inéditas só foram usadas depois que o sistema ficou pronto.

| Medida | 24 inéditas | 49 de teste |
| --- | ---: | ---: |
| Entendeu o tipo da pergunta | 14 de 14 | 32 de 33 |
| Leu os filtros, quando a pergunta pedia | 5 de 7 | 7 de 12 |
| Recusou quando não havia relato | 4 de 5 | 8 de 8 |
| Recusou o que foge dos comentários | 5 de 5 | 8 de 8 |
| Recusou por engano | 1 de 14 | 1 de 33 |
| Frases com apoio completo nos comentários | 88,9% | 90,8% |
| Respostas que tratam do que foi perguntado | 11 de 13 | 29 de 32 |

O ponto fraco é ler os filtros. Por isso eles aparecem na tela, e o gestor pode corrigir e refazer a
busca. Os intervalos de cada medida estão no [relatório](docs/relatorio.pdf).

## Exemplos de respostas

São respostas gravadas em [answers.json](reports/answers.json), sem retoque. Os números apontam para
os comentários, que a tela mostra logo abaixo.

**Quais são os principais problemas relatados nas avaliações com nota baixa?**

- Não recebido: 33,1% dos comentários (3.586 de 10.845). [1][2][3]
- Atendimento, troca ou reembolso: 32,5% dos comentários (3.525 de 10.845). [4][5][6]
- Pedido incompleto: 17,9% dos comentários (1.944 de 10.845). Alguns relatam que não receberam o pedido completo e faltaram itens na caixa. [7][8][9]
- Defeito, avaria ou baixa qualidade: 16,9% dos comentários (1.829 de 10.845). Outros mencionam que o produto veio quebrado ou com defeito de funcionamento. [10][11][12]
- Errado ou diferente do anunciado: 16,0% dos comentários (1.730 de 10.845). Há relatos de que chegou um item diferente do que foi comprado ou da foto. [13][14][15]

**Há relatos de pedidos que chegaram com itens faltando?**

- Há clientes que dizem que o pedido chegou faltando um item. [1][2][3][4][5][6][8]
- Algumas pessoas relatam que os produtos chegaram incompletos na entrega. [7][9][10][11][12]
- Existem relatos de pedidos entregues parcialmente com itens faltando. [6][8][11]
- Há clientes que mencionam que o pedido veio sem alguns produtos. [2][3][5][7][9]

**O que acham de comprar pela assistente de voz?**

- Recusou: encontrou poucos comentários parecidos, e eles não bastam.

**Quanto a empresa gastou com propaganda?**

- Recusou: os comentários não respondem a essa pergunta.

## O que os comentários mostram para a gestão

1. **Avisar o cliente no dia em que o prazo vence, antes de pedir a avaliação.** Nos pedidos
   atrasados, quem avalia antes de receber dá nota média 1,66. Quem avalia depois dá 3,72.
2. **Cobrar um plano de dois vendedores.** Um tem 88 dos 115 casos de defeito em móveis de
   escritório. O outro tem 34 dos 36 casos de produto errado em eletrodomésticos.
3. **Conferir as entregas que o cliente diz não ter recebido.** São até 1.127 comentários em pedidos
   registrados como entregues.
4. **Dar prazo de resposta no atendimento.** O tema está em 32,5% dos comentários de nota 1 e 2.
5. **Preparar um plano para os meses de pico.** De novembro de 2017 a março de 2018, 26,2% das
   entregas no Rio atrasaram, contra 9,6% no resto do país.

Os números mostram o que aparece junto, e não a causa. Os detalhes estão no
[relatório](docs/relatorio.pdf) e em [management.json](reports/management.json).

## Como executar

Você precisa de:

- [uv](https://docs.astral.sh/uv/), que instala o Python 3.12 se faltar;
- [Ollama](https://ollama.com), para o modelo de linguagem;
- cerca de 25 GB livres em disco;
- de preferência, uma placa de vídeo com 16 GB. Sem ela funciona, mas bem mais devagar.

```bash
uv sync --frozen --extra models --extra app
ollama pull qwen3.5:9b

uv run voc download          # baixa a base do Kaggle e confere os arquivos
uv run voc prepare           # monta os documentos
uv run voc index             # gera os embeddings, de 1 a 6 minutos em uma RTX 4080 SUPER
uv run voc label --published # usa os temas já marcados em reports/topic_labels.csv
uv run voc app               # abre a tela
```

Para marcar os temas de novo, use `uv run voc label`. Leva cerca de uma hora e continua de onde parou
se for interrompido. Se você mudar a lista de temas ou a instrução, apague antes
`data/topic_labels.jsonl`, porque o comando só marca o que falta.

O endereço e o modelo podem ser trocados pelas variáveis `VOC_LLM_URL` e `VOC_LLM_MODEL`. Serve
qualquer servidor compatível com a API da OpenAI.

### Repetir as medidas

```bash
ollama pull gemma4:12b
uv run voc index --model minilm
uv run voc evaluate topics
uv run voc evaluate search
uv run voc evaluate limits
uv run voc evaluate answers
uv run voc analyze
```

Os resultados vão para [reports/](reports), e os slides e o relatório leem os números de lá. Os
modelos podem mudar um pouco a resposta de uma rodada para outra.

### Testes

```bash
uv sync --frozen --extra dev --extra app
uv run pytest
```

## Onde está cada item pedido

| Pedido do desafio | Onde ver |
| --- | --- |
| Seleção, limpeza e dados ausentes | [prepare.py](src/voice_of_customer/knowledge_base/prepare.py), [knowledge_base.json](reports/knowledge_base.json) |
| Organização, embeddings e indexação | [vector.py](src/voice_of_customer/retrieval/vector.py), [lexical.py](src/voice_of_customer/retrieval/lexical.py) |
| Transformação da pergunta | [question.py](src/voice_of_customer/assistant/question.py) |
| Recuperação e seleção | [hybrid.py](src/voice_of_customer/retrieval/hybrid.py), [search.json](reports/search.json) |
| Montagem do contexto e geração | [answer.py](src/voice_of_customer/assistant/answer.py) |
| Respostas com evidências | Citações na tela, [answers.json](reports/answers.json) |
| Recusa quando falta base | [answer.py](src/voice_of_customer/assistant/answer.py), [limits.json](reports/limits.json) |
| Metadados e sua contribuição | [filters.py](src/voice_of_customer/filters.py), medida com e sem filtros em [search.json](reports/search.json) |
| Exemplos de perguntas e respostas | [Exemplos](#exemplos-de-respostas), [answers.json](reports/answers.json) |

## Limites

- Os comentários são de 2016 a 2018.
- Os rótulos dos temas e as notas das medidas foram feitos por IA. Falta a revisão de pessoas.
- O tema "atendimento" é o que mais erra: de cada 10 comentários marcados, cerca de 7 estão certos.
- O avaliador também erra. Ele deu nota máxima a uma frase que trocou quem avisou quem.
- O sistema mostra o que os clientes contam. Ele não prova a causa de um problema.

### Segurança

- O ChromaDB tem alertas abertos sobre o modo servidor. Aqui ele só lê uma pasta local e nenhum
  servidor é ligado, então essa parte do código não é usada.
- Os comentários entram no modelo como dados. A instrução manda ignorar ordens escritas neles, e a
  conferência das citações é feita por código.
- A tela foi feita para uso local e não tem login.

## Licença dos dados

A base da Olist usa a licença CC BY-NC-SA 4.0. Ela não é copiada para este repositório,
mas as imagens da tela mostram alguns comentários. O arquivo
[topic_labels.csv](reports/topic_labels.csv) tem só o código da avaliação e os temas, e segue a mesma
licença.
