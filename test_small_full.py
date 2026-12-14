from faster_whisper import WhisperModel
import soundfile as sf
import time
import sys

sys.stdout.reconfigure(encoding='utf-8')

audio_path = 'storage/recordings/f1d24a6b-d2f5-4536-bdde-f15f98a3c199.wav'

print("Running WhisperModel('small') on full 49s audio...")
t0 = time.time()
model = WhisperModel('small', device='cpu', compute_type='int8')
segs, info = model.transcribe(
    audio_path,
    beam_size=3,
    temperature=0.0,
    repetition_penalty=1.2,
    no_speech_threshold=0.6,
    vad_filter=True,
    vad_parameters=dict(min_silence_duration_ms=500, threshold=0.4)
)

print(f"Detected language: {info.language} ({info.language_probability:.2f})")
results = []
for s in segs:
    line = f"[{s.start:5.2f}s - {s.end:5.2f}s] (avg_logprob={s.avg_logprob:.3f}, no_speech={s.no_speech_prob:.3f}): {s.text.strip()}"
    print(line)
    results.append(line)

dur = time.time() - t0
print(f"\nTotal execution time for 49.09s audio: {dur:.2f}s (Real-Time Factor: {dur/49.09:.2f}x)")

with open('small_model_full_transcript.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(results))
