"""
Sabha AI - Configuration & Environment Management
Government-Grade Offline Meeting Intelligence System
"""

import os
from pathlib import Path
from pydantic import BaseModel
from app import __version__ as _APP_VERSION

# Enforce strict offline air-gap policy for AI libraries
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Base directory for the Sabha AI application
BASE_DIR = Path(__file__).resolve().parent.parent

# Storage Paths
STORAGE_DIR = BASE_DIR / "storage"
RECORDINGS_DIR = STORAGE_DIR / "recordings"
EXPORTS_DIR = STORAGE_DIR / "exports"
DB_DIR = STORAGE_DIR / "db"
LOGS_DIR = STORAGE_DIR / "logs"
MODELS_CACHE_DIR = STORAGE_DIR / "models_cache"
BACKUP_DIR = STORAGE_DIR / "backups"

# Ensure all directories exist
for directory in [STORAGE_DIR, RECORDINGS_DIR, EXPORTS_DIR, DB_DIR, LOGS_DIR, MODELS_CACHE_DIR, BACKUP_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Database Configuration
DATABASE_URL = f"sqlite:///{DB_DIR / 'sabhaai_offline.db'}"

# Application Settings
APP_NAME = "Sabha AI"
APP_SUBTITLE = "Government-Grade Offline Meeting Intelligence"
APP_VERSION = _APP_VERSION
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
OFFLINE_MODE_DEFAULT = True

# Audio Recording Settings
AUDIO_SAMPLE_RATE = 16000  # 16kHz standard for Whisper & Pyannote
AUDIO_CHANNELS = 1         # Mono audio
AUDIO_SUBTYPE = "PCM_16"    # Lossless 16-bit PCM WAV
AUDIO_CHUNK_DURATION_SEC = 2.0  # Buffer chunks for live level calculation

# AI Model Profiles
# Profiles balance latency vs precision on CPU/GPU institutional hardware
MODEL_PROFILES = {
    "FAST": {
        "whisper_model": "base",
        "compute_type": "int8",
        "beam_size": 2,
        "description": "Optimized for speed on standard office desktop CPUs. Low latency."
    },
    "BALANCED": {
        "whisper_model": "large-v3-turbo",
        "compute_type": "int8",
        "beam_size": 3,
        "description": "Production default: High-precision multilingual & Hinglish speech recognition on CPU."
    },
    "ACCURATE": {
        "whisper_model": "large-v3-turbo",
        "compute_type": "int8",
        "beam_size": 5,
        "description": "High accuracy transcription for formal hearings, multilingual & accented speech."
    }
}

DEFAULT_MODEL_PROFILE = "BALANCED"

# ==============================================================================
# PRODUCTION ASR AUTHORITATIVE CONFIGURATION (Points 5, 14, 17)
# DO NOT change these constants without updating the architecture contract.
# Any code path that uses ASR MUST use these values as the source of truth.
# Silent fallback to another model is PERMANENTLY PROHIBITED.
# ==============================================================================

# The single production ASR model. All recordings use this unless the operator
# explicitly selects a different profile via the meeting creation API.
PRODUCTION_ASR_MODEL = "large-v3-turbo"   # Faster-Whisper model size (Primary Production)
PRODUCTION_ASR_PROFILE = "BALANCED"     # Default profile key
NO_SILENT_ASR_FALLBACK = True           # If True, ASR failure = error, never silent switch

# ASR Anti-Hallucination Configuration (Points 3, 8)
# These are the ONLY decoding parameters used in production.
# Modifying these requires re-running WER/CER regression tests.
ASR_ANTI_HALLUCINATION_CONFIG = {
    "beam_size": 3,
    "temperature": 0.0,                  # Deterministic decoding — no sampling randomness
    "condition_on_previous_text": False,  # Eliminates hallucination loops
    "compression_ratio_threshold": 2.4,  # Drops repetitive garbage tokens
    "no_speech_threshold": 0.6,          # Blocks silence/noise from becoming speech
    "log_prob_threshold": -1.0,          # Filters low-confidence hallucinations
    "repetition_penalty": 1.2,           # Eliminates intra-segment phrase repetitions
    "vad_filter": True,                  # Voice activity detection enabled
    "vad_min_silence_ms": 500,
    "vad_threshold": 0.4,
    "vad_speech_pad_ms": 300,
    "word_timestamps": True,             # Required for precise speaker alignment
}

# Local LLM Authoritative Configuration (Qwen3 / Ollama)
# Single authoritative configuration point for the entire application
LOCAL_LLM_PROVIDER = "ollama"
LOCAL_LLM_MODEL = os.environ.get("SABHA_LLM_MODEL", "qwen3:4b")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_LLM_MODEL = LOCAL_LLM_MODEL  # Backward-compatible alias
LOCAL_LLM_EXPECTED_FAMILY = "Qwen3"
LOCAL_LLM_FALLBACK_DEFAULT = False  # Strict Government Policy: Silent fallback is OFF by default
# Upper limit for ONE model call. The answer is streamed, so when the limit is reached the text
# written so far is still used instead of being thrown away.
LLM_TIMEOUT_SECONDS = int(os.environ.get("SABHA_LLM_TIMEOUT", "1500"))
# A call is abandoned when the model sends nothing for this long (also covers the silent phase
# while the model is loaded and reads the prompt, which takes minutes on a CPU-only laptop).
LLM_STALL_TIMEOUT_SECONDS = int(os.environ.get("SABHA_LLM_STALL_TIMEOUT", "600"))


def _total_ram_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        return 16.0


# 8 GB laptops: the 4B model needs about 3 GB of RAM while it runs. Two settings keep it out of
# the page file there (measured on a Ryzen 5 5500U / 8 GB: 1.7 -> 4 tokens per second):
#   - memory-mapped weights (Ollama otherwise keeps a second private copy of the model in RAM),
#   - a 4096-token window (the runner also caches old prompts up to one full window).
LOW_MEMORY_MACHINE = _total_ram_gb() < 12.0

# Context window sent to Ollama on EVERY call. Ollama's own default silently truncates a meeting
# transcript, which is why this is set explicitly. Keep it identical across calls: changing
# num_ctx between calls forces Ollama to reload the model.
LLM_NUM_CTX = int(os.environ.get("SABHA_LLM_NUM_CTX", "4096" if LOW_MEMORY_MACHINE else "8192"))
# True / False = sent to Ollama as use_mmap, None = leave Ollama's default.
_mmap_env = os.environ.get("SABHA_LLM_USE_MMAP", "").strip().lower()
LLM_USE_MMAP = True if _mmap_env in ("1", "true", "yes") else False if _mmap_env in ("0", "false", "no") else (True if LOW_MEMORY_MACHINE else None)
# Tokens the model may write for the minutes of one transcript part.
LLM_MINUTES_MAX_OUTPUT_TOKENS = 1100
# Transcript tokens analysed per LLM call: what is left of the window after the instructions
# (~800 tokens) and the answer. Larger parts are not better for a small model, hence the cap.
LLM_CHUNK_TOKEN_BUDGET = max(900, min(3400, LLM_NUM_CTX - 800 - LLM_MINUTES_MAX_OUTPUT_TOKENS - 150))
# Estimated transcript tokens translated per LLM call (Hindi/English transcript generation).
LLM_TRANSLATION_BATCH_TOKENS = 700
# The transcript enhancer can ask the LLM to rewrite every turn (one model call per turn).
# On CPU-only laptops that takes longer than the meeting itself and replaces the spoken
# Hindi with English, so the pipeline keeps it off: the Hindi and English transcripts are
# produced by the batched translation step instead.
TRANSCRIPT_ENHANCER_USE_LLM = os.environ.get("SABHA_ENHANCER_USE_LLM", "0") == "1"
# Generate the Hindi + English transcripts automatically when a meeting finishes processing.
AUTO_TRANSLATE_TRANSCRIPT = os.environ.get("SABHA_AUTO_TRANSLATE", "1") != "0"
# Start the local Ollama daemon automatically when it is installed but not running.
OLLAMA_AUTOSTART = os.environ.get("SABHA_OLLAMA_AUTOSTART", "1") != "0"

# System Metadata
ORGANIZATION_DEFAULT = "Government of India / Public Sector Enterprise"
DEFAULT_SECURITY_CLASSIFICATION = "INTERNAL / OFFICIAL RECORD"
