# Voz do cliente

Tech Challenge — Fase 4 · FIAP Pós-Tech AI Scientist
Kevin Barreto da Silva — RM374637

Assistente para explorar as avaliações de clientes da Olist. O gestor pergunta em português e
recebe uma resposta apoiada nos comentários dos clientes, com as evidências à vista. Quando a
base não sustenta a resposta, o assistente informa isso.

O projeto está em construção. Esta versão contém a base de conhecimento e a busca
de avaliações.

## Dados

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
licença CC BY-NC-SA 4.0. Os dados não são redistribuídos aqui: o comando `voc download` obtém a
base no Kaggle e compara cada arquivo com a versão registrada em
[config/sources.json](config/sources.json).

| Etapa | Avaliações |
| --- | ---: |
| Linhas na fonte | 99.224 |
| Avaliações únicas | 98.410 |
| Sem título nem mensagem | 56.040 |
| Texto sem nenhuma letra ("10", "...") | 232 |
| **Documentos na base de conhecimento** | **42.138** |

Decisões da preparação:

- **Uma avaliação, um documento.** A mediana é de 9 palavras e o máximo, de 48. Dividir textos
  tão curtos separaria o problema do seu contexto.
- **Avaliação ligada a mais de um pedido conta uma vez.** São 789 casos. Os metadados vêm do
  pedido em pior situação de entrega.
- **Limpeza mínima.** Espaços e caracteres inválidos são corrigidos. Acentos e negações ficam,
  porque "recebi" e "não recebi" são relatos opostos.
- **Ausentes não são preenchidos.** Avaliações sem texto ficam fora da busca, mas são mantidas
  nas contagens por nota. Produto sem categoria recebe `uncategorized`.
- **Repetidos são marcados, não apagados.** Há 34.947 textos distintos. A repetição importa para
  medir frequência e atrapalha na hora de mostrar evidências variadas.

Cada documento leva nota, data, categoria, estado e situação da entrega. As contagens completas
estão em [reports/knowledge_base.json](reports/knowledge_base.json).

## Busca

1. **Filtros** por nota, situação da entrega, categoria, estado e período da compra, aplicados
   antes das duas buscas.
2. **Busca por palavras** (BM25), com acentos removidos e palavras reduzidas ao radical. A negação
   é mantida.
3. **Busca por significado**, com embeddings BGE-M3 guardados no ChromaDB.
4. **Fusão** das duas listas por Reciprocal Rank Fusion, que usa a posição e dispensa comparar
   pontuações de escalas diferentes.
5. **Reordenação** dos 50 primeiros pelo BGE Reranker v2-m3, que lê pergunta e comentário juntos.
6. **Textos iguais aparecem uma vez**, para dar lugar a evidências diferentes.

O MiniLM multilíngue também pode ser indexado, para comparação (`voc index --model minilm`).

## Como executar

Requer [uv](https://docs.astral.sh/uv/), que instala o Python 3.12 se necessário.

```bash
uv sync --frozen --extra models
uv run voc download
uv run voc prepare
uv run voc index
```

A indexação usa a placa de vídeo quando há uma com CUDA. Em uma RTX 4080 SUPER, levou cerca de
6 minutos, com o download do modelo.

Testes: `uv sync --frozen --extra dev` e `uv run pytest`.
