from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "config" / "sources.json"
RAW = ROOT / "data" / "raw"
DOCUMENTS = ROOT / "data" / "documents.parquet"
REVIEWS = ROOT / "data" / "reviews.parquet"
INDEXES = ROOT / "data" / "indexes"
REPORTS = ROOT / "reports"
KNOWLEDGE_BASE_REPORT = REPORTS / "knowledge_base.json"
EVALUATION = ROOT / "evaluation"
QUESTIONS = EVALUATION / "questions.json"
CHALLENGE_QUESTIONS = EVALUATION / "challenge_questions.json"
HARD_QUESTIONS = EVALUATION / "hard_questions.json"
JUDGMENTS = EVALUATION / "judgments.json"
JUDGMENTS_CHECK = EVALUATION / "judgments_check.json"
TOPICS_GOLD = EVALUATION / "topics_gold.json"
TOPIC_LABELS = ROOT / "data" / "topic_labels.jsonl"
PUBLISHED_LABELS = REPORTS / "topic_labels.csv"
