from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
FONTES = RAIZ / "config" / "fontes.json"
BRUTO = RAIZ / "data" / "bruto"
DOCUMENTOS = RAIZ / "data" / "documentos.parquet"
AVALIACOES = RAIZ / "data" / "avaliacoes.parquet"
RELATORIO_BASE = RAIZ / "reports" / "base.json"
