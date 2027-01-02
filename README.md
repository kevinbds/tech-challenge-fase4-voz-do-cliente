# Voz do cliente

Tech Challenge, fase 4 · FIAP Pós-Tech AI Scientist
Kevin Barreto da Silva · RM374637

O gestor pergunta em português, e o sistema responde com o que os clientes da Olist escreveram. Cada
frase da resposta aponta os comentários que a sustentam. Quando eles não bastam, o sistema avisa e
não responde.

![Resposta com os comentários que o sistema usou](docs/telas/relatos.png)

- [Relatório técnico](docs/relatorio.pdf)
- [Apresentação](docs/apresentacao.pdf)

## O que o sistema responde

| Pergunta | O que acontece |
| --- | --- |
| "O que os clientes relatam sobre a entrega?" | Busca os comentários do assunto e resume, com citações |
| "Quais são os principais problemas?" | Conta os temas em todos os comentários e mostra exemplos |
| "Qual foi o lucro em 2018?" | Recusa: comentário de cliente não fala disso |
| "O que acham de pagar com Pix?" | Recusa: não há comentário sobre o assunto |
| "Qual a nota média do Ceará?" | Mostra a contagem de temas, com um aviso de que ela pode não responder |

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

### Por que cada escolha

| Escolha | Motivo |
| --- | --- |
| BGE-M3 nos embeddings | Entende português e ordenou melhor que o MiniLM: nDCG de 0,723 contra 0,598. Não testei um modelo só de português, como o BERTimbau |
| ChromaDB | Guarda os vetores em disco, roda sem servidor e filtra pelos dados do pedido na própria busca. Usa cosseno, com índice HNSW |
| BM25 junto com embeddings | Um acha o termo exato, e o outro acha a mesma ideia em outras palavras |
| Qwen 3.5 9B na resposta | Cabe na placa de 16 GB com os outros modelos e devolve a resposta em um formato fixo. Não comparei com outro modelo |
| Gemma 4 12B nas notas | É de outra família, para o Qwen não dar nota a si mesmo |
| 50 candidatos e 12 comentários | Foram escolhas minhas, sem teste. Doze textos curtos o gestor consegue ler |
| Temperatura 0 e semente fixa | Para a resposta variar pouco |
| Sem LangChain | O caminho é curto e fixo. Com funções simples, cada etapa pode ser testada sozinha |

## Base de conhecimento

Os dados vêm do
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
Uso cinco tabelas: avaliações, pedidos, clientes, itens e produtos. Pagamentos, localização e o
cadastro de vendedores ficaram de fora, porque não ajudam a entender um comentário.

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
parte dos comentários úteis conhecidos que apareceu. nDCG@10 também dá valor à ordem. O recall parece
baixo porque há de 11 a 41 comentários úteis por pergunta e só 10 vagas: o máximo seria 0,47.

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
  para 0,400 quando os filtros saem. Comentário de outro estado ou categoria conta como erro. A
  comparação é na versão sem reescrita. A que está em uso, com filtros, fez 0,914.
- **A pergunta reescrita não melhorou a ordem.** Com a nota mínima de relevância que uso, ela evita
  recusas por engano: foram 2 de 11 sem ela e nenhuma com ela. Sem a nota mínima, essas recusas somem
  mesmo sem a reescrita. Na próxima versão, eu testaria sem as duas.
- Nesta medida, a busca recebe os filtros certos. A leitura dos filtros é medida em "Respostas".

### Temas

Quatro formas de marcar temas foram comparadas em 200 comentários de teste. O F1 junta acerto e
cobertura, e 1 é perfeito. O valor é a média de nove temas, sem o "outro". O agrupamento é um K-means
sobre os embeddings, e o classificador é uma regressão logística. O modelo de linguagem recebe só a
lista de temas e as regras.

| Forma | F1 |
| --- | ---: |
| Agrupamento automático | 0,611 |
| Lista de palavras-chave | 0,664 |
| Classificador treinado | 0,752 |
| **Modelo de linguagem (em uso)** | **0,880** |

### Respostas

As 24 perguntas inéditas só foram usadas depois que o sistema ficou pronto. Quem escreveu foi outra
IA, que não leu o código.

| Medida | 24 inéditas | 49 de teste |
| --- | ---: | ---: |
| Entendeu o tipo da pergunta | 14 de 14 | 32 de 33 |
| Leu os filtros, quando a pergunta pedia | 5 de 7 | 7 de 12 |
| Recusou quando não havia relato | 4 de 5 | 8 de 8 |
| Recusou o que foge dos comentários | 5 de 5 | 8 de 8 |
| Recusou por engano | 1 de 14 | 1 de 33 |
| Frases com apoio completo nos comentários | 88,9% | 90,8% |
| Respostas que tratam do que foi perguntado | 11 de 13 | 29 de 32 |

O ponto fraco é ler os filtros. Em "Quais temas aparecem nas avaliações de pedidos entregues com
atraso?", por exemplo, o sistema esqueceu o filtro e contou a base toda. Por isso os filtros aparecem
na tela, e o gestor pode corrigir e refazer a busca. Os intervalos de cada medida estão no
[relatório](docs/relatorio.pdf).

As 17 perguntas citadas no enunciado também foram respondidas, e estão em
[challenge.json](reports/challenge.json). A resposta típica leva cerca de 4 segundos.

Também testei 22 perguntas que a contagem de temas não sabe responder, como comparar dois estados. O
sistema recusou 3 e avisou nas outras 19. O resultado está em [hard.json](reports/hard.json).

## Exemplos de respostas

São respostas gravadas em [answers.json](reports/answers.json), sem retoque. Os números apontam para
os comentários, que a tela mostra logo abaixo.

**Quais são os principais problemas relatados nas avaliações com nota baixa?**

- Não recebido: 33,1% dos comentários (3.586 de 10.845). [1][2][3]
- Atendimento, troca ou reembolso: 32,5% dos comentários (3.525 de 10.845). [4][5][6]
- Pedido incompleto: 17,9% dos comentários (1.944 de 10.845). Alguns relatam que não receberam o pedido completo e faltaram itens na caixa. [7][8][9]
- Defeito, avaria ou baixa qualidade: 16,9% dos comentários (1.829 de 10.845). Outros mencionam que o produto veio quebrado ou com defeito de funcionamento. [10][11][12]
- Errado ou diferente do anunciado: 16,0% dos comentários (1.730 de 10.845). Há relatos de que chegou um item diferente do que foi comprado ou da foto. [13][14][15]

**Quem comprou perfumaria e deu nota baixa reclama do cheiro, da fixação ou de o perfume ser falso?**

- Há clientes que dizem que a fragrância é muito fraca. [1]
- Há clientes que afirmam que o perfume parece ser falsificado ou falso. [3][6][7][9][10][11]
- Alguns clientes reclamam que o produto não tem fixação e o cheiro sai logo. [4][5][8][12]
- Outros mencionam que a embalagem é diferente da foto do site ou que a tampa veio solta. [7][8][9][10]

**O que acham de comprar pela assistente de voz?**

- Os comentários que encontrei não bastam para responder com segurança.

**Quanto a empresa gastou com propaganda?**

- Os comentários dos clientes não respondem a essa pergunta. Posso ajudar com o que eles contam sobre entrega, produtos e atendimento.

## O que os comentários mostram para a gestão

1. **Avisar o cliente no dia em que o prazo vence, antes de pedir a avaliação.** Nos pedidos
   atrasados, quem avalia antes de receber dá nota média 1,66. Quem avalia depois dá 3,72.
2. **Pedir um plano a quatro vendedores.** São os de relógios, eletrodomésticos, decoração e
   ferramentas de jardim. Cada um tem pelo menos o dobro de queixas dos outros da sua categoria. Em
   relógios, 17,0% dos comentários dele falam de defeito, contra 5,9% dos outros.
3. **Conferir as entregas que o cliente diz não ter recebido.** São até 1.127 comentários em pedidos
   registrados como entregues no prazo.
4. **Dar prazo de resposta no atendimento.** O tema está em cerca de 32% dos comentários de nota 1 e
   2, e é a maior queixa nos pedidos entregues no prazo.
5. **Descobrir o que travou as entregas entre novembro de 2017 e março de 2018.** No Rio, 26,2%
   atrasaram, contra 9,6% no resto do país. No começo de 2017, isso não aconteceu.

E os elogios? Em toda a base, 30% dos comentários elogiam o produto, 29% a loja e 29% a entrega.

Atraso e nota baixa aparecem juntos, mas isso não prova que um causa o outro. Os detalhes estão no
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

O endereço, o modelo e a chave podem ser trocados pelas variáveis `VOC_LLM_URL`, `VOC_LLM_MODEL` e
`VOC_LLM_KEY`. O servidor precisa seguir o formato da API da OpenAI e aceitar resposta em JSON Schema.
Se ele ficar fora do seu computador, os comentários vão para ele.

### Repetir as medidas

```bash
ollama pull gemma4:12b
uv run voc index --model minilm
uv run voc evaluate topics
uv run voc evaluate search
uv run voc evaluate limits
uv run voc evaluate answers
uv run voc evaluate challenge
uv run voc evaluate hard
uv run voc analyze
```

Os resultados vão para [reports/](reports). Os modelos podem mudar um pouco a resposta de uma rodada
para outra. Os slides e o relatório leem os números de lá. Para gerar os dois de novo:

```bash
uv run python docs/build_slides.py
uv run python docs/build_report.py
uv run --with playwright playwright install chromium
uv run --with playwright python docs/build_pdf.py
```

### Testes

```bash
uv sync --frozen --extra dev --extra models --extra app
uv run pytest
```

## Onde está cada item pedido

| Pedido do desafio | Onde ver |
| --- | --- |
| Seleção, limpeza e dados ausentes | [prepare.py](src/voice_of_customer/knowledge_base/prepare.py), [knowledge_base.json](reports/knowledge_base.json) |
| Organização, embeddings e indexação | [vector.py](src/voice_of_customer/retrieval/vector.py), [lexical.py](src/voice_of_customer/retrieval/lexical.py) |
| Transformação da pergunta | [question.py](src/voice_of_customer/assistant/question.py) |
| Justificativa das decisões | [Por que cada escolha](#por-que-cada-escolha), [relatório](docs/relatorio.pdf) |
| Recuperação e seleção | [hybrid.py](src/voice_of_customer/retrieval/hybrid.py), [search.json](reports/search.json) |
| Montagem do contexto e geração | [answer.py](src/voice_of_customer/assistant/answer.py) |
| Respostas com evidências | Citações na tela, [answers.json](reports/answers.json) |
| Recusa quando falta base | [answer.py](src/voice_of_customer/assistant/answer.py), [limits.json](reports/limits.json) |
| Metadados e sua contribuição | [filters.py](src/voice_of_customer/filters.py), medida com e sem filtros em [search.json](reports/search.json) |
| Exemplos de perguntas e respostas | [Exemplos](#exemplos-de-respostas), [answers.json](reports/answers.json) |

## Limites

- Os comentários são de 2016 a 2018.
- Os rótulos dos temas e as notas das medidas foram feitos por IA. Ninguém revisou ainda.
- O sistema só conta os temas da lista. Ele não compara grupos nem períodos.
- O filtro vai só até o estado. Uma pergunta sobre Curitiba usa o Paraná inteiro.
- O tema "atendimento" é o que mais erra: de cada 10 comentários marcados, cerca de 7 estão certos.
- O avaliador também erra. Ele deu nota máxima a uma frase errada: ela dizia que a loja foi avisada do
  atraso, quando foi o cliente que ligou e soube.

### Segurança e dados pessoais

- Alguns comentários trazem telefone do cliente. Por isso tudo roda no computador, e os textos não
  estão no repositório. Em uso real, eu esconderia esses dados antes de montar o índice, como pede a
  LGPD.
- O ChromaDB tem alertas abertos sobre o modo servidor. Aqui ele só lê uma pasta local e nenhum
  servidor é ligado, então essa parte do código não é usada. Há alertas também em orjson, pillow,
  setuptools e torch, que vêm de outras bibliotecas. Atualizo quando houver versão corrigida que
  não mude os modelos medidos.
- Os comentários entram no modelo como dados. A instrução manda ignorar ordens escritas neles, e a
  conferência das citações é feita por código.
- A tela foi feita para uso local e não tem login.

## Licença dos dados

A base da Olist usa a licença CC BY-NC-SA 4.0. Ela não é copiada para este repositório,
mas as imagens da tela e o relatório mostram alguns comentários. O arquivo
[topic_labels.csv](reports/topic_labels.csv) tem só o código da avaliação e os temas, e segue a mesma
licença.
