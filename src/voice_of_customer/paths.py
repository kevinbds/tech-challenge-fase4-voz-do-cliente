from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "config" / "sources.json"
RAW = ROOT / "data" / "raw"
DOCUMENTS = ROOT / "data" / "documents.parquet"
REVIEWS = ROOT / "data" / "reviews.parquet"
INDEXES = ROOT / "data" / "indexes"
KNOWLEDGE_BASE_REPORT = ROOT / "reports" / "knowledge_base.json"
EVALUATION = ROOT / "evaluation"
TOPICS_GOLD = EVALUATION / "topics_gold.json"
TOPIC_LABELS = ROOT / "data" / "topic_labels.jsonl"
