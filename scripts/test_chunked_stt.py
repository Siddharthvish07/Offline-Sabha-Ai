import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding='utf-8')

import soundfile as sf
import numpy as np
from faster_whisper import WhisperModel
from app.config import MODELS_CACHE_DIR

def test_chunked_stt():
    audio_path = "storage/recordings/31ee6e5c-44f7-4f9a-9b9f-1fc3c9d70b03.wav"
    audio_data, sr = sf.read(audio_path, dtype="float32")
    
    model = WhisperModel(str(MODELS_CACHE_DIR / "large-v3-turbo"), device="cpu", compute_type="int8", cpu_threads=4)
    
    # Let's inspect vad speech segments using model's vad
    from faster_whisper.vad import get_speech_timestamps
    vad_segments = get_speech_timestamps(audio_data, min_silence_duration_ms=500, threshold=0.4)
    print(f"Total VAD speech segments: {len(vad_segments)}")
    
    # Test first 8 vad segments
    for idx, seg in enumerate(vad_segments[:8], 1):
        s_time = seg['start'] / sr
        e_time = seg['end'] / sr
        chunk = audio_data[seg['start']:seg['end']]
        if len(chunk) < sr * 0.5:
            continue
            
        # Detect language on this specific chunk
        _, chunk_info = model.transcribe(chunk, language=None, beam_size=1)
        det_lang = chunk_info.language
        prob = chunk_info.language_probability
        
        # Transcribe with detected language
        sub_segs, _ = model.transcribe(chunk, language=det_lang, beam_size=3)
        txt = " ".join(s.text.strip() for s in sub_segs)
        print(f"{idx:02d}. [{s_time:05.2f} - {e_time:05.2f}] ({det_lang}:{prob:.2f}) -> {txt}")

if __name__ == "__main__":
    test_chunked_stt()
