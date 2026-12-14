import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding='utf-8')

import soundfile as sf
import numpy as np
from faster_whisper import WhisperModel
from app.config import MODELS_CACHE_DIR, PRODUCTION_ASR_PROFILE, MODEL_PROFILES

def test_snippet():
    audio_path = "storage/recordings/31ee6e5c-44f7-4f9a-9b9f-1fc3c9d70b03.wav"
    audio_data, sr = sf.read(audio_path, dtype="float32")
    
    # Slice 54.0s to 68.0s
    start_s, end_s = 54.0, 68.0
    slice_data = audio_data[int(start_s * sr):int(end_s * sr)]
    print(f"Slice duration: {len(slice_data)/sr:.2f}s, RMS: {np.sqrt(np.mean(slice_data**2)):.4f}")
    
    config = MODEL_PROFILES[PRODUCTION_ASR_PROFILE]
    model_size = config["whisper_model"]
    resolved_path = str(MODELS_CACHE_DIR / model_size) if (MODELS_CACHE_DIR / model_size).exists() else model_size
    print(f"Loading {resolved_path}...")
    model = WhisperModel(resolved_path, device="cpu", compute_type="int8", cpu_threads=4)
    
    print("\n--- Test 1: Forced language='en' (what happened previously) ---")
    segs1, _ = model.transcribe(slice_data, language="en", beam_size=3)
    for s in list(segs1):
        print(f"EN: [{s.start + start_s:.2f}-{s.end + start_s:.2f}] {s.text}")

    print("\n--- Test 2: Forced language='hi' ---")
    segs2, _ = model.transcribe(slice_data, language="hi", beam_size=3)
    for s in list(segs2):
        print(f"HI: [{s.start + start_s:.2f}-{s.end + start_s:.2f}] {s.text}")

    print("\n--- Test 3: Language auto-detect on this slice ---")
    segs3, info3 = model.transcribe(slice_data, language=None, beam_size=3)
    print(f"Detected: {info3.language} (prob: {info3.language_probability:.2f})")
    for s in list(segs3):
        print(f"AUTO: [{s.start + start_s:.2f}-{s.end + start_s:.2f}] {s.text}")

if __name__ == "__main__":
    test_snippet()
