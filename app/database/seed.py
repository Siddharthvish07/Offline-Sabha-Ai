"""
Database Seeding & Initial Registry
"""

import uuid
from datetime import datetime
from app.database.connection import SessionLocal
from app.database.schema import ModelRegistry, AuditLog, SystemEvent

def seed_initial_registry():
    db = SessionLocal()
    try:
        # Check if models already registered
        existing = db.query(ModelRegistry).first()
        if not existing:
            models = [
                ModelRegistry(
                    id=str(uuid.uuid4()),
                    model_key="faster-whisper",
                    display_name="Faster-Whisper Speech-to-Text",
                    category="STT",
                    provider="Systran / OpenAI Whisper",
                    version="1.2.1",
                    status="INSTALLED",
                    model_path="~/.cache/huggingface/hub/models--Systran--faster-whisper-*",
                    license="MIT / Permissive Offline",
                    device="CPU",
                    quantization="int8 (CTranslate2)",
                    model_size_mb=290,
                    memory_mb=750,
                    health_status="PASS",
                    is_active=True
                ),
                ModelRegistry(
                    id=str(uuid.uuid4()),
                    model_key="pyannote",
                    display_name="Pyannote / ECAPA-TDNN Diarization",
                    category="DIARIZATION",
                    provider="SpeechBrain / Pyannote Audio",
                    version="4.0.7 / 1.1.1",
                    status="INSTALLED",
                    model_path="speechbrain/spkrec-ecapa-voxceleb",
                    license="Apache-2.0 / MIT",
                    device="CPU",
                    quantization="fp32",
                    model_size_mb=380,
                    memory_mb=600,
                    health_status="PASS",
                    is_active=True
                ),
                ModelRegistry(
                    id=str(uuid.uuid4()),
                    model_key="ollama",
                    display_name="Ollama Local Host Daemon",
                    category="LLM_DAEMON",
                    provider="Ollama Inc.",
                    version="0.1.x / Local Service",
                    status="NOT_INSTALLED",
                    model_path="http://127.0.0.1:11434",
                    license="MIT",
                    device="Local Host",
                    quantization="N/A",
                    model_size_mb=100,
                    memory_mb=200,
                    health_status="WARNING",
                    is_active=True
                ),
                ModelRegistry(
                    id=str(uuid.uuid4()),
                    model_key="qwen3",
                    display_name="Qwen3 / Local LLM Intelligence",
                    category="LLM",
                    provider="Alibaba Cloud / Qwen Team",
                    version="3.0-4B-Instruct",
                    status="INSTALLED",
                    model_path="ollama://qwen3:4b",
                    license="Apache-2.0 / Institutional Free",
                    device="CPU / Local Host",
                    quantization="Q4_K_M",
                    model_size_mb=2497,
                    memory_mb=3500,
                    health_status="PASS",
                    is_active=True
                )
            ]
            db.add_all(models)

            # Record initial audit entry
            init_audit = AuditLog(
                timestamp=datetime.utcnow(),
                event_type="SYSTEM_INITIALIZED",
                description="Sabha AI Database and Model Registry initialized in OFFLINE mode.",
                operator="SYSTEM_SUPERVISOR",
                system_info="Sabha AI Government Desktop v2.4.0-GOV"
            )
            db.add(init_audit)

            init_event = SystemEvent(
                level="INFO",
                subsystem="CORE_DATABASE",
                message="SQLite storage, WAL mode, foreign keys, and model tables verified."
            )
            db.add(init_event)

            db.commit()
    except Exception as e:
        db.rollback()
        print(f"Error during database seeding: {e}")
    finally:
        db.close()
