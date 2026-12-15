"""
Database package init with automatic SQLite column migrations
"""
from sqlalchemy import text
from app.database.connection import engine, Base, SessionLocal, get_db
import app.database.schema

def migrate_missing_columns():
    """Ensure newly added columns exist in existing SQLite database files"""
    migrations = [
        ("model_registry", "provider", "VARCHAR(100) DEFAULT 'Local'"),
        ("model_registry", "device", "VARCHAR(50) DEFAULT 'cpu'"),
        ("model_registry", "quantization", "VARCHAR(50) DEFAULT 'int8'"),
        ("model_registry", "model_size_mb", "INTEGER DEFAULT 0"),
        ("model_registry", "health_status", "VARCHAR(50) DEFAULT 'PASS'"),
        ("decisions", "original_ai_text", "TEXT"),
        ("decisions", "final_text", "TEXT"),
        ("decisions", "provenance_label", "VARCHAR(50) DEFAULT 'AI-DERIVED'"),
        ("action_items", "original_ai_text", "TEXT"),
        ("action_items", "final_text", "TEXT"),
        ("action_items", "provenance_label", "VARCHAR(50) DEFAULT 'AI-DERIVED'"),
        ("deadlines", "verification_status", "VARCHAR(50) DEFAULT 'PENDING'"),
        ("deadlines", "verified_by", "VARCHAR(100)"),
        ("deadlines", "verified_at", "DATETIME"),
        ("deadlines", "provenance_label", "VARCHAR(50) DEFAULT 'AI-DERIVED'"),
        ("meetings", "ai_engine", "VARCHAR(50) DEFAULT 'QWEN3'"),
        ("meetings", "llm_model", "VARCHAR(100) DEFAULT 'qwen3:4b'"),
        ("meetings", "ai_provider", "VARCHAR(50) DEFAULT 'ollama'"),
        ("meetings", "ai_model_family", "VARCHAR(50) DEFAULT 'Qwen3'"),
        ("meetings", "ai_model_tag", "VARCHAR(100) DEFAULT 'qwen3:4b'"),
        ("meetings", "ai_model_digest", "VARCHAR(128)"),
        ("meetings", "ai_processing_timestamp", "DATETIME"),
        ("decisions", "provider", "VARCHAR(50) DEFAULT 'ollama'"),
        ("decisions", "model_family", "VARCHAR(50) DEFAULT 'Qwen3'"),
        ("decisions", "model_tag", "VARCHAR(100) DEFAULT 'qwen3:4b'"),
        ("decisions", "model_version", "VARCHAR(50)"),
        ("decisions", "model_digest", "VARCHAR(128)"),
        ("decisions", "processing_timestamp", "DATETIME"),
        ("action_items", "provider", "VARCHAR(50) DEFAULT 'ollama'"),
        ("action_items", "model_family", "VARCHAR(50) DEFAULT 'Qwen3'"),
        ("action_items", "model_tag", "VARCHAR(100) DEFAULT 'qwen3:4b'"),
        ("action_items", "model_version", "VARCHAR(50)"),
        ("action_items", "model_digest", "VARCHAR(128)"),
        ("action_items", "processing_timestamp", "DATETIME"),
        ("deadlines", "provider", "VARCHAR(50) DEFAULT 'ollama'"),
        ("deadlines", "model_family", "VARCHAR(50) DEFAULT 'Qwen3'"),
        ("deadlines", "model_tag", "VARCHAR(100) DEFAULT 'qwen3:4b'"),
        ("deadlines", "model_version", "VARCHAR(50)"),
        ("deadlines", "model_digest", "VARCHAR(128)"),
        ("deadlines", "processing_timestamp", "DATETIME"),
        ("ai_insights", "provider", "VARCHAR(50) DEFAULT 'ollama'"),
        ("ai_insights", "model_family", "VARCHAR(50) DEFAULT 'Qwen3'"),
        ("ai_insights", "model_tag", "VARCHAR(100) DEFAULT 'qwen3:4b'"),
        ("ai_insights", "model_digest", "VARCHAR(128)"),
        ("ai_insights", "processing_timestamp", "DATETIME"),
        ("speakers", "speaker_cluster_id", "VARCHAR(50)"),
        ("speakers", "embedding_metadata", "TEXT"),
        ("speakers", "confidence", "FLOAT DEFAULT 1.0"),
        ("speakers", "verification_status", "VARCHAR(50) DEFAULT 'DIARIZED'"),
        ("transcripts", "enhanced_text", "TEXT"),
        ("transcript_segments", "enhanced_text", "TEXT"),
        ("speaker_transcripts", "raw_text", "TEXT"),
        ("speaker_transcripts", "enhanced_text", "TEXT"),
        ("speaker_transcripts", "is_enhanced", "BOOLEAN DEFAULT 0"),
        ("speaker_transcripts", "correction_notes", "TEXT"),
        ("speaker_transcripts", "text_hi", "TEXT"),
        ("speaker_transcripts", "text_en", "TEXT"),
        ("speaker_transcripts", "text_hinglish", "TEXT"),
        ("meetings", "translation_status", "VARCHAR(30) DEFAULT 'NOT_STARTED'"),
    ]
    # Create new tables if not yet in DB (qwen_retry_attempts added in v2.5)
    with engine.connect() as conn:
        try:
            conn.execute(text("SELECT 1 FROM qwen_retry_attempts LIMIT 1"))
        except Exception:
            # Table does not exist — create it now via SQLAlchemy metadata
            from app.database.schema import QwenRetryAttempt
            QwenRetryAttempt.__table__.create(engine, checkfirst=True)
    with engine.connect() as conn:
        for table, column, col_def in migrations:
            try:
                # Check if column exists
                check_sql = text(f"PRAGMA table_info({table});")
                result = conn.execute(check_sql).fetchall()
                existing_cols = [row[1] for row in result]
                if existing_cols and column not in existing_cols:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {col_def};"))
                    conn.commit()
            except Exception:
                pass

def init_db():
    """Create all tables, migrate schema, and perform initial seeding"""
    Base.metadata.create_all(bind=engine)
    migrate_missing_columns()
    from app.database.seed import seed_initial_registry
    seed_initial_registry()
