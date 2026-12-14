import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faster_whisper import WhisperModel
from app.config import MODELS_CACHE_DIR, PRODUCTION_ASR_PROFILE, MODEL_PROFILES

def test_modes():
    audio_path = "storage/recordings/31ee6e5c-44f7-4f9a-9b9f-1fc3c9d70b03.wav"
    config = MODEL_PROFILES[PRODUCTION_ASR_PROFILE]
    model_size = config["whisper_model"]
    resolved_path = str(MODELS_CACHE_DIR / model_size) if (MODELS_CACHE_DIR / model_size).exists() else model_size
    print(f"Loading {resolved_path}...")
    model = WhisperModel(resolved_path, device="cpu", compute_type="int8", cpu_threads=4)
    
    # Mode 1: Default (language=None)
    print("\n--- MODE 1: language=None ---")
    segs1, info1 = model.transcribe(audio_path, beam_size=3, language=None, task="transcribe")
    print(f"Detected: {info1.language} (prob: {info1.language_probability:.3f})")
    for s in list(segs1)[:8]:
        print(f"[{s.start:.2f}-{s.end:.2f}] {s.text}")

    # Mode 2: language='hi'
    print("\n--- MODE 2: language='hi' ---")
    segs2, info2 = model.transcribe(audio_path, beam_size=3, language="hi", task="transcribe")
    for s in list(segs2)[:8]:
        print(f"[{s.start:.2f}-{s.end:.2f}] {s.text}")

    # Mode 3: language=None with Hinglish/Hindi initial_prompt
    print("\n--- MODE 3: language=None + Hinglish initial_prompt ---")
    prompt = "Yeh meeting Hindi aur English (Hinglish) me hai. Baat cheet mein Hindi aur English words hain."
    segs3, info3 = model.transcribe(audio_path, beam_size=3, language=None, initial_prompt=prompt, task="transcribe")
    print(f"Detected: {info3.language} (prob: {info3.language_probability:.3f})")
    for s in list(segs3)[:8]:
        print(f"[{s.start:.2f}-{s.end:.2f}] {s.text}")

if __name__ == "__main__":
    test_modes()
