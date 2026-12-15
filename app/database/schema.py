"""
Sabha AI - Comprehensive Relational Database Schema
Implements 6 distinct data layers, complete traceability, auditability, and normalized entities.
"""

from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Float, Text, Boolean, DateTime,
    ForeignKey, Index
)
from sqlalchemy.orm import relationship
from app.database.connection import Base

# ==============================================================================
# 1. CORE MEETING ENTITY
# ==============================================================================
class Meeting(Base):
    __tablename__ = "meetings"

    id = Column(String(36), primary_key=True)  # UUID
    title = Column(String(255), nullable=False, default="Untitled Meeting")
    department = Column(String(255), default="General Administration")
    chair_person = Column(String(255), default="Chairperson / Meeting Lead")
    location = Column(String(255), default="Conference Room 1")
    scheduled_date = Column(DateTime, default=datetime.utcnow)
    duration_seconds = Column(Float, default=0.0)
    status = Column(String(50), default="CREATED")  # CREATED, RECORDING, PROCESSING, COMPLETED, FAILED, QWEN3_UNAVAILABLE
    model_profile = Column(String(50), default="BALANCED")  # FAST, BALANCED, ACCURATE
    language_code = Column(String(10), default="auto")        # auto, en, hi, hinglish
    ai_engine = Column(String(50), default="QWEN3")         # QWEN3, DETERMINISTIC_FALLBACK
    llm_model = Column(String(100), default="qwen3:4b")   # Configurable Qwen identifier in Ollama
    ai_provider = Column(String(50), default="ollama")      # Ollama, Local Rule-Based NLP
    ai_model_family = Column(String(50), default="Qwen3")   # Qwen3, Qwen2.5, etc.
    ai_model_tag = Column(String(100), default="qwen3:4b")
    ai_model_digest = Column(String(128), nullable=True)    # SHA-256 model digest/hash
    ai_processing_timestamp = Column(DateTime, nullable=True)
    # Hindi + English transcript generation: NOT_STARTED, RUNNING, COMPLETED, PARTIAL, FAILED
    translation_status = Column(String(30), default="NOT_STARTED")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    recording = relationship("Recording", back_populates="meeting", uselist=False, cascade="all, delete-orphan")
    transcript = relationship("Transcript", back_populates="meeting", uselist=False, cascade="all, delete-orphan")
    transcript_segments = relationship("TranscriptSegment", back_populates="meeting", cascade="all, delete-orphan")
    speakers = relationship("Speaker", back_populates="meeting", cascade="all, delete-orphan")
    speaker_segments = relationship("SpeakerSegment", back_populates="meeting", cascade="all, delete-orphan")
    speaker_transcripts = relationship("SpeakerTranscript", back_populates="meeting", cascade="all, delete-orphan")
    topics = relationship("Topic", back_populates="meeting", cascade="all, delete-orphan")
    decisions = relationship("Decision", back_populates="meeting", cascade="all, delete-orphan")
    action_items = relationship("ActionItem", back_populates="meeting", cascade="all, delete-orphan")
    deadlines = relationship("Deadline", back_populates="meeting", cascade="all, delete-orphan")
    ai_insights = relationship("AiInsight", back_populates="meeting", cascade="all, delete-orphan")
    ai_sources = relationship("AiSource", back_populates="meeting", cascade="all, delete-orphan")
    minutes = relationship("MeetingMinutes", back_populates="meeting", uselist=False, cascade="all, delete-orphan")
    exports = relationship("Export", back_populates="meeting", cascade="all, delete-orphan")
    processing_job = relationship("ProcessingJob", back_populates="meeting", uselist=False, cascade="all, delete-orphan")
    lineage_records = relationship("SegmentDataLineage", back_populates="meeting", cascade="all, delete-orphan")
    processing_runs = relationship("ProcessingRun", backref="meeting", cascade="all, delete-orphan")
    audio_quality_reports = relationship("AudioQualityReport", backref="meeting", cascade="all, delete-orphan")
    asr_run_audits = relationship("AsrRunAudit", backref="meeting", cascade="all, delete-orphan")
    qwen_retry_attempts = relationship("QwenRetryAttempt", backref="meeting", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_meeting_created_at", "created_at"),
        Index("idx_meeting_status", "status"),
    )

# ==============================================================================
# LAYER 1: ORIGINAL AUDIO RECORDING (Immutable)
# ==============================================================================
class Recording(Base):
    __tablename__ = "recordings"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), unique=True, nullable=False)
    file_path = Column(String(512), nullable=False)
    file_size_bytes = Column(Integer, default=0)
    sample_rate = Column(Integer, default=16000)
    channels = Column(Integer, default=1)
    duration_seconds = Column(Float, default=0.0)
    format = Column(String(20), default="WAV")
    sha256_hash = Column(String(64), nullable=True)  # Checksum for forensic tamper evidence
    created_at = Column(DateTime, default=datetime.utcnow)

    meeting = relationship("Meeting", back_populates="recording")
    audio_segments = relationship("AudioSegment", back_populates="recording", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_recording_meeting_id", "meeting_id"),
    )

class AudioSegment(Base):
    __tablename__ = "audio_segments"

    id = Column(String(36), primary_key=True)
    recording_id = Column(String(36), ForeignKey("recordings.id"), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    start_time = Column(Float, nullable=False)
    end_time = Column(Float, nullable=False)
    file_path = Column(String(512), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    recording = relationship("Recording", back_populates="audio_segments")

# ==============================================================================
# LAYER 2: RAW TRANSCRIPT (Immutable Speech-to-Text from Faster-Whisper)
# ==============================================================================
class Transcript(Base):
    __tablename__ = "transcripts"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), unique=True, nullable=False)
    raw_text = Column(Text, nullable=False)
    enhanced_text = Column(Text, nullable=True)  # Contextually enhanced full meeting text
    detected_language = Column(String(20), default="en")
    model_name = Column(String(50), default="faster-whisper")
    model_version = Column(String(50), default="base")
    is_raw = Column(Boolean, default=True)  # Raw flag guaranteed immutable
    created_at = Column(DateTime, default=datetime.utcnow)

    meeting = relationship("Meeting", back_populates="transcript")
    segments = relationship("TranscriptSegment", back_populates="transcript", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_transcript_meeting_id", "meeting_id"),
    )

class TranscriptSegment(Base):
    __tablename__ = "transcript_segments"

    id = Column(String(36), primary_key=True)
    transcript_id = Column(String(36), ForeignKey("transcripts.id"), nullable=False)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    segment_index = Column(Integer, nullable=False)
    start_time = Column(Float, nullable=False)
    end_time = Column(Float, nullable=False)
    text = Column(Text, nullable=False)
    enhanced_text = Column(Text, nullable=True)  # Contextually enhanced segment text
    confidence = Column(Float, default=1.0)
    words_json = Column(Text, nullable=True)  # Detailed timestamped word tokens

    transcript = relationship("Transcript", back_populates="segments")
    meeting = relationship("Meeting", back_populates="transcript_segments")

    __table_args__ = (
        Index("idx_tseg_meeting_id", "meeting_id"),
        Index("idx_tseg_start_time", "start_time"),
    )

# ==============================================================================
# LAYER 3: SPEAKER DIARIZATION (Pyannote Speaker Segmentation)
# ==============================================================================
class Speaker(Base):
    __tablename__ = "speakers"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    speaker_label = Column(String(50), nullable=False)  # Speaker A, Speaker B, Speaker C
    display_name = Column(String(100), nullable=True)   # Verified human name if user assigns
    speaker_cluster_id = Column(String(50), nullable=True)  # Meeting-local cluster centroid identifier
    embedding_metadata = Column(Text, nullable=True)        # JSON metadata of centroid or embedding stats
    confidence = Column(Float, default=1.0)
    verification_status = Column(String(50), default="DIARIZED")  # DIARIZED, VERIFIED
    speaking_time_seconds = Column(Float, default=0.0)
    turn_count = Column(Integer, default=0)
    first_appearance_seconds = Column(Float, default=0.0)
    last_appearance_seconds = Column(Float, default=0.0)

    meeting = relationship("Meeting", back_populates="speakers")
    speaker_segments = relationship("SpeakerSegment", back_populates="speaker", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_speaker_meeting_id", "meeting_id"),
    )

class SpeakerSegment(Base):
    __tablename__ = "speaker_segments"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    speaker_id = Column(String(36), ForeignKey("speakers.id"), nullable=False)
    start_time = Column(Float, nullable=False)
    end_time = Column(Float, nullable=False)
    confidence = Column(Float, default=1.0)

    meeting = relationship("Meeting", back_populates="speaker_segments")
    speaker = relationship("Speaker", back_populates="speaker_segments")

    __table_args__ = (
        Index("idx_spkseg_meeting_id", "meeting_id"),
        Index("idx_spkseg_start_time", "start_time"),
    )

# ==============================================================================
# LAYER 4: SPEAKER-WISE TRANSCRIPT (Aligned Diarization + Speech-to-Text)
# ==============================================================================
class SpeakerTranscript(Base):
    __tablename__ = "speaker_transcripts"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    speaker_id = Column(String(36), ForeignKey("speakers.id"), nullable=False)
    transcript_segment_id = Column(String(36), ForeignKey("transcript_segments.id"), nullable=True)
    start_time = Column(Float, nullable=False)
    end_time = Column(Float, nullable=False)
    text = Column(Text, nullable=False)                  # User-facing transcript text (enhanced)
    raw_text = Column(Text, nullable=True)              # Permanent raw Whisper text for audit
    enhanced_text = Column(Text, nullable=True)         # Contextually enhanced text
    is_enhanced = Column(Boolean, default=False)        # Flag whether contextual enhancement modified text
    correction_notes = Column(Text, nullable=True)      # JSON list of specific phonetic corrections made
    text_hi = Column(Text, nullable=True)               # Hindi (Devanagari) version of this turn
    text_en = Column(Text, nullable=True)               # English version of this turn
    text_hinglish = Column(Text, nullable=True)         # Natural Hinglish (Latin) version of this turn
    layer = Column(Integer, default=4)                  # Layer 4 identifier

    meeting = relationship("Meeting", back_populates="speaker_transcripts")
    speaker = relationship("Speaker")

    __table_args__ = (
        Index("idx_spktrans_meeting_id", "meeting_id"),
        Index("idx_spktrans_start_time", "start_time"),
    )

# ==============================================================================
# PROCESSING RUN — Versioned pipeline execution tracking (Point 19)
# Every call to run_pipeline() creates a new ProcessingRun row.
# Original audio and raw ASR are never overwritten across runs.
# ==============================================================================
class ProcessingRun(Base):
    """
    Tracks every pipeline execution for a meeting.
    Reprocessing creates a NEW row — prior runs remain auditable.
    """
    __tablename__ = "processing_runs"

    id = Column(String(36), primary_key=True)           # processing_run_id
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    run_number = Column(Integer, default=1)              # 1 = first, 2 = reprocess, etc.
    trigger = Column(String(50), default="INITIAL")     # INITIAL, REPROCESS, RETRY
    whisper_model = Column(String(50), nullable=False)
    whisper_profile = Column(String(50), nullable=False)
    language_mode = Column(String(20), default="auto")  # auto, en, hi, etc.
    detected_language = Column(String(20), nullable=True)
    language_probability = Column(Float, nullable=True)
    microphone_device = Column(String(255), nullable=True)
    microphone_index = Column(Integer, nullable=True)
    audio_duration_seconds = Column(Float, nullable=True)
    audio_sha256 = Column(String(64), nullable=True)
    vad_enabled = Column(Boolean, default=True)
    asr_segment_count = Column(Integer, default=0)
    silence_rejected_count = Column(Integer, default=0)
    inaudible_count = Column(Integer, default=0)
    speaker_count = Column(Integer, default=0)
    qwen3_attempt_id = Column(String(36), nullable=True)
    status = Column(String(30), default="RUNNING")      # RUNNING, COMPLETED, FAILED
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    duration_seconds = Column(Float, nullable=True)
    app_version = Column(String(50), default="2.5.0-GOV")

    __table_args__ = (
        Index("idx_procrun_meeting_id", "meeting_id"),
        Index("idx_procrun_status", "status"),
    )

# ==============================================================================
# AUDIO QUALITY REPORT — Pre-ASR audio inspection gate (Point 9)
# ==============================================================================
class AudioQualityReport(Base):
    """
    Stores audio quality inspection results before ASR is run.
    If quality_pass=False, ASR is not run and segments are marked [AUDIO QUALITY TOO LOW].
    """
    __tablename__ = "audio_quality_reports"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    processing_run_id = Column(String(36), nullable=True)
    sample_rate = Column(Integer, nullable=True)
    channels = Column(Integer, nullable=True)
    bit_depth = Column(String(20), nullable=True)
    duration_seconds = Column(Float, nullable=True)
    rms_level = Column(Float, nullable=True)             # Root Mean Square energy
    peak_level = Column(Float, nullable=True)            # Peak amplitude
    clipping_detected = Column(Boolean, default=False)   # Peak >= 0.99
    silence_ratio = Column(Float, nullable=True)         # Fraction of silent frames
    snr_estimate_db = Column(Float, nullable=True)       # Estimated signal-to-noise ratio
    quality_pass = Column(Boolean, default=True)         # False = ASR should not run
    quality_flags = Column(Text, nullable=True)          # JSON list of flags
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_aqr_meeting_id", "meeting_id"),
    )

# ==============================================================================
# ASR RUN AUDIT — Deterministic configuration record per ASR run (Point 24)
# ==============================================================================
class AsrRunAudit(Base):
    """
    Stores complete ASR execution metadata for every transcription run.
    Enables reproducibility, debugging, and regression analysis.
    """
    __tablename__ = "asr_run_audits"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    processing_run_id = Column(String(36), nullable=True)
    audio_hash = Column(String(64), nullable=True)       # SHA-256 of audio file
    audio_duration_seconds = Column(Float, nullable=True)
    microphone_device = Column(String(255), nullable=True)
    asr_model = Column(String(50), nullable=False)       # e.g. "small"
    asr_model_version = Column(String(50), nullable=True)
    language_mode = Column(String(20), default="auto")
    detected_language = Column(String(20), nullable=True)
    language_probability = Column(Float, nullable=True)
    vad_enabled = Column(Boolean, default=True)
    vad_min_silence_ms = Column(Integer, nullable=True)
    vad_threshold = Column(Float, nullable=True)
    vad_speech_pad_ms = Column(Integer, nullable=True)
    beam_size = Column(Integer, nullable=True)
    temperature = Column(Float, nullable=True)
    no_speech_threshold = Column(Float, nullable=True)
    compression_ratio_threshold = Column(Float, nullable=True)
    log_prob_threshold = Column(Float, nullable=True)
    repetition_penalty = Column(Float, nullable=True)
    condition_on_previous_text = Column(Boolean, default=False)
    segment_count = Column(Integer, default=0)
    silence_rejected_count = Column(Integer, default=0)
    inaudible_count = Column(Integer, default=0)
    processing_time_seconds = Column(Float, nullable=True)
    error_status = Column(String(50), nullable=True)     # None = success
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_asr_audit_meeting_id", "meeting_id"),
        Index("idx_asr_audit_run_id", "processing_run_id"),
    )

# ==============================================================================
# LAYER 5 & 6: AI-GENERATED INSIGHTS & HUMAN VERIFICATION
# ==============================================================================

class Topic(Base):
    __tablename__ = "topics"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    title = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    start_time = Column(Float, nullable=True)
    end_time = Column(Float, nullable=True)
    importance = Column(String(20), default="MEDIUM")  # HIGH, MEDIUM, LOW

    meeting = relationship("Meeting", back_populates="topics")

    __table_args__ = (
        Index("idx_topic_meeting_id", "meeting_id"),
    )

class Decision(Base):
    __tablename__ = "decisions"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    decision_text = Column(Text, nullable=False)           # Original AI proposed text (never overwritten)
    original_ai_text = Column(Text, nullable=True)        # Explicit immutable record of raw AI output
    final_text = Column(Text, nullable=True)              # Human-verified or edited text
    source_speaker_id = Column(String(36), nullable=True)
    source_speaker_label = Column(String(50), nullable=True)
    source_start_time = Column(Float, nullable=True)
    source_end_time = Column(Float, nullable=True)
    source_segment_ids = Column(Text, nullable=True)      # Comma separated or JSON array
    ai_confidence = Column(Float, default=0.90)
    provenance_label = Column(String(50), default="AI-DERIVED")  # AI SUGGESTION, AI-DERIVED, SOURCE VERIFIED, HUMAN VERIFIED

    # Model Provenance (Government Requirement)
    provider = Column(String(50), default="ollama")
    model_family = Column(String(50), default="Qwen3")
    model_tag = Column(String(100), default="qwen3:4b")
    model_version = Column(String(50), nullable=True)
    model_digest = Column(String(128), nullable=True)
    processing_timestamp = Column(DateTime, default=datetime.utcnow)

    # Human Verification Layer (Layer 6)
    verification_status = Column(String(20), default="PROPOSED")  # PROPOSED, ACCEPTED, EDITED, REJECTED
    verified_by = Column(String(100), nullable=True)
    verified_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    meeting = relationship("Meeting", back_populates="decisions")

    __table_args__ = (
        Index("idx_decision_meeting_id", "meeting_id"),
        Index("idx_decision_verification", "verification_status"),
    )

class ActionItem(Base):
    __tablename__ = "action_items"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    task_description = Column(Text, nullable=False)        # Original AI proposed task
    original_ai_text = Column(Text, nullable=True)        # Explicit immutable record of raw AI output
    final_text = Column(Text, nullable=True)              # Human-verified or edited task
    assigned_speaker_id = Column(String(36), nullable=True)
    assigned_speaker_label = Column(String(50), nullable=True)
    assigned_name = Column(String(100), nullable=True)
    deadline_text = Column(String(100), nullable=True)
    source_start_time = Column(Float, nullable=True)
    source_end_time = Column(Float, nullable=True)
    source_segment_ids = Column(Text, nullable=True)
    provenance_label = Column(String(50), default="AI-DERIVED")

    # Model Provenance (Government Requirement)
    provider = Column(String(50), default="ollama")
    model_family = Column(String(50), default="Qwen3")
    model_tag = Column(String(100), default="qwen3:4b")
    model_version = Column(String(50), nullable=True)
    model_digest = Column(String(128), nullable=True)
    processing_timestamp = Column(DateTime, default=datetime.utcnow)

    # Human Verification & Execution Status
    verification_status = Column(String(20), default="PROPOSED")  # PROPOSED, ACCEPTED, EDITED, REJECTED
    status = Column(String(30), default="PENDING")                 # PENDING, IN_PROGRESS, COMPLETED
    verified_by = Column(String(100), nullable=True)
    verified_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    meeting = relationship("Meeting", back_populates="action_items")

    __table_args__ = (
        Index("idx_action_meeting_id", "meeting_id"),
        Index("idx_action_verification", "verification_status"),
    )

class Deadline(Base):
    __tablename__ = "deadlines"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    deadline_date_str = Column(String(100), nullable=False)
    description = Column(Text, nullable=False)
    responsible_party = Column(String(100), nullable=True)
    source_timestamps = Column(String(100), nullable=True)
    provenance_label = Column(String(50), default="AI-DERIVED")

    # Model Provenance (Government Requirement)
    provider = Column(String(50), default="ollama")
    model_family = Column(String(50), default="Qwen3")
    model_tag = Column(String(100), default="qwen3:4b")
    model_version = Column(String(50), nullable=True)
    model_digest = Column(String(128), nullable=True)
    processing_timestamp = Column(DateTime, default=datetime.utcnow)

    verification_status = Column(String(20), default="PROPOSED")  # PROPOSED, ACCEPTED, EDITED, REJECTED
    verified_by = Column(String(100), nullable=True)
    verified_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    meeting = relationship("Meeting", back_populates="deadlines")

    __table_args__ = (
        Index("idx_deadline_meeting_id", "meeting_id"),
    )

class AiInsight(Base):
    __tablename__ = "ai_insights"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    insight_type = Column(String(50), nullable=False)  # summary, key_point, executive_note, follow_up
    title = Column(String(255), nullable=True)
    content = Column(Text, nullable=False)
    model_name = Column(String(50), default="qwen3")
    model_version = Column(String(50), default="4b-instruct")

    # Model Provenance (Government Requirement)
    provider = Column(String(50), default="ollama")
    model_family = Column(String(50), default="Qwen3")
    model_tag = Column(String(100), default="qwen3:4b")
    model_digest = Column(String(128), nullable=True)
    processing_timestamp = Column(DateTime, default=datetime.utcnow)

    created_at = Column(DateTime, default=datetime.utcnow)

    meeting = relationship("Meeting", back_populates="ai_insights")

    __table_args__ = (
        Index("idx_insight_meeting_id", "meeting_id"),
        Index("idx_insight_type", "insight_type"),
    )

# ==============================================================================
# TRACEABILITY MATRIX (Government Requirement)
# Every AI-generated output is tied directly to source audio timestamps and segments
# ==============================================================================
class AiSource(Base):
    __tablename__ = "ai_sources"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    entity_type = Column(String(50), nullable=False)  # decision, action_item, summary, topic
    entity_id = Column(String(36), nullable=False)
    segment_id = Column(String(36), nullable=True)
    timestamp_start = Column(Float, nullable=False)
    timestamp_end = Column(Float, nullable=False)
    speaker_label = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    meeting = relationship("Meeting", back_populates="ai_sources")

    __table_args__ = (
        Index("idx_source_meeting_id", "meeting_id"),
        Index("idx_source_entity", "entity_type", "entity_id"),
    )

# ==============================================================================
# STRUCTURED MINUTES OF MEETING (MoM)
# ==============================================================================
class MeetingMinutes(Base):
    __tablename__ = "meeting_minutes"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), unique=True, nullable=False)
    title = Column(String(255), nullable=False)
    meeting_date = Column(DateTime, default=datetime.utcnow)
    location = Column(String(255), default="Boardroom 1")
    attendees_json = Column(Text, nullable=True)
    agenda = Column(Text, nullable=True)
    discussion_summary = Column(Text, nullable=True)
    decisions_summary = Column(Text, nullable=True)
    actions_summary = Column(Text, nullable=True)
    formal_mom_markdown = Column(Text, nullable=False)
    status = Column(String(30), default="DRAFT")  # DRAFT, APPROVED, FINALIZED
    version = Column(Integer, default=1)
    approved_by = Column(String(100), nullable=True)
    approved_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    meeting = relationship("Meeting", back_populates="minutes")

# ==============================================================================
# EXPORTS REPOSITORY
# ==============================================================================
class Export(Base):
    __tablename__ = "exports"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    export_type = Column(String(20), nullable=False)  # PDF, DOCX, JSON, CSV, TXT, WAV
    file_path = Column(String(512), nullable=False)
    file_size_bytes = Column(Integer, default=0)
    created_by = Column(String(100), default="System Operator")
    created_at = Column(DateTime, default=datetime.utcnow)

    meeting = relationship("Meeting", back_populates="exports")

    __table_args__ = (
        Index("idx_export_meeting_id", "meeting_id"),
    )

# ==============================================================================
# IMMUTABLE AUDIT LOG (Government Audit Trail)
# ==============================================================================
class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    event_type = Column(String(100), nullable=False)
    description = Column(Text, nullable=False)
    operator = Column(String(100), default="OFFLINE_OPERATOR")
    meeting_id = Column(String(36), nullable=True)
    ip_address = Column(String(50), default="127.0.0.1")
    system_info = Column(String(255), default="Sabha AI Desktop / Windows Local")
    metadata_json = Column(Text, nullable=True)

    __table_args__ = (
        Index("idx_audit_timestamp", "timestamp"),
        Index("idx_audit_meeting_id", "meeting_id"),
        Index("idx_audit_event_type", "event_type"),
    )

# ==============================================================================
# MODEL REGISTRY
# ==============================================================================
class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id = Column(String(36), primary_key=True)
    model_key = Column(String(50), unique=True, nullable=False)  # faster-whisper, pyannote, ollama, qwen3
    display_name = Column(String(100), nullable=False)
    category = Column(String(50), nullable=False)               # STT, DIARIZATION, LLM_DAEMON, LLM
    provider = Column(String(100), default="Open Source")
    version = Column(String(50), default="1.0.0")
    status = Column(String(30), default="INSTALLED")            # INSTALLED, NOT_INSTALLED, READY, ERROR
    model_path = Column(String(512), nullable=True)
    license = Column(String(100), default="Open Source / Government Permitted")
    device = Column(String(50), default="CPU")
    quantization = Column(String(50), default="int8")
    model_size_mb = Column(Integer, default=500)
    memory_mb = Column(Integer, default=500)                    # RAM Requirement
    health_status = Column(String(20), default="PASS")          # PASS, WARNING, FAIL
    is_active = Column(Boolean, default=True)

# ==============================================================================
# QWEN3 RETRY ATTEMPT AUDIT LOG (Point 16 — Each attempt is independently tracked)
# ==============================================================================
class QwenRetryAttempt(Base):
    """
    Stores every Qwen3 inference attempt for a meeting.
    Each retry creates a NEW row — previous attempts remain permanently auditable.
    Status is derived from actual execution, never manually overridden.
    """
    __tablename__ = "qwen_retry_attempts"

    id = Column(String(36), primary_key=True)          # attempt_id (new UUID per attempt)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    attempt_number = Column(Integer, default=1)         # 1 = first run, 2 = first retry, etc.
    trigger = Column(String(50), default="PIPELINE")    # PIPELINE, MANUAL_RETRY, API_RETRY
    model_tag = Column(String(100), nullable=False)
    model_digest = Column(String(128), nullable=True)
    provider = Column(String(50), default="Ollama")
    started_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    duration_seconds = Column(Float, nullable=True)
    status = Column(String(30), default="RUNNING")      # RUNNING, COMPLETED, FAILED, TIMED_OUT, PARSE_ERROR
    error_message = Column(Text, nullable=True)
    response_truncated = Column(Boolean, default=False) # True if num_predict limit hit
    decisions_count = Column(Integer, default=0)
    actions_count = Column(Integer, default=0)

    __table_args__ = (
        Index("idx_qwen_attempt_meeting_id", "meeting_id"),
        Index("idx_qwen_attempt_status", "status"),
    )

# ==============================================================================
# PROCESSING JOBS & PIPELINE TRACKING
# ==============================================================================
class ProcessingJob(Base):
    __tablename__ = "processing_jobs"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), unique=True, nullable=False)
    current_step = Column(Integer, default=1)  # 1 to 7
    step_name = Column(String(100), default="Saving recording")
    progress_percent = Column(Float, default=0.0)
    status = Column(String(30), default="PENDING")  # PENDING, RUNNING, COMPLETED, FAILED
    error_message = Column(Text, nullable=True)
    step_details_json = Column(Text, nullable=True)
    started_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)

    meeting = relationship("Meeting", back_populates="processing_job")

    __table_args__ = (
        Index("idx_job_meeting_id", "meeting_id"),
    )

# ==============================================================================
# SYSTEM EVENTS
# ==============================================================================
class SystemEvent(Base):
    __tablename__ = "system_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_time = Column(DateTime, default=datetime.utcnow)
    level = Column(String(20), default="INFO")  # INFO, WARNING, ERROR, CRITICAL
    subsystem = Column(String(50), nullable=False)
    message = Column(Text, nullable=False)
    details_json = Column(Text, nullable=True)

# ==============================================================================
# DATA LINEAGE & SEGMENT AUDIT TRACKING (Requirement 30)
# ==============================================================================
class SegmentDataLineage(Base):
    __tablename__ = "segment_data_lineage"

    id = Column(String(36), primary_key=True)
    meeting_id = Column(String(36), ForeignKey("meetings.id"), nullable=False)
    segment_id = Column(String(36), nullable=False)
    audio_start = Column(Float, nullable=False)
    audio_end = Column(Float, nullable=False)
    speaker_cluster_id = Column(String(50), nullable=True)
    raw_whisper_text = Column(Text, nullable=False)
    normalized_text = Column(Text, nullable=True)
    display_text = Column(Text, nullable=False)
    qwen3_generated_text = Column(Text, nullable=True)
    processing_stage = Column(String(50), default="RAW_WHISPER")
    explanation = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    meeting = relationship("Meeting", back_populates="lineage_records")

    __table_args__ = (
        Index("idx_lineage_meeting_id", "meeting_id"),
        Index("idx_lineage_segment_id", "segment_id"),
    )

