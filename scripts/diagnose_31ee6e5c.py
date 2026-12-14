import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database.connection import SessionLocal
from app.database.schema import Meeting, Recording, TranscriptSegment, SpeakerTranscript
from app.services.speaker_diarizer import SpeakerDiarizer
from app.services.transcript_aligner import TranscriptAligner
from app.services.speech_to_text import SpeechToTextService

def test_alignment():
    meeting_id = "31ee6e5c-44f7-4f9a-9b9f-1fc3c9d70b03"
    audio_path = Path("storage/recordings/31ee6e5c-44f7-4f9a-9b9f-1fc3c9d70b03.wav")
    db = SessionLocal()
    segments = db.query(TranscriptSegment).filter(TranscriptSegment.meeting_id == meeting_id).order_by(TranscriptSegment.start_time).all()
    raw_segments_dicts = [
        {"id": s.id, "start": s.start_time, "end": s.end_time, "text": s.text, "words_json": s.words_json}
        for s in segments
    ]
    db.close()
    
    diarizer = SpeakerDiarizer()
    diar_turns = diarizer.diarize(audio_path=audio_path, known_transcript_segments=raw_segments_dicts)
    print(f"Total Diarized turns: {len(diar_turns)}")
    unique_spks = sorted(list(set(t["speaker_label"] for t in diar_turns)))
    print(f"Unique speakers detected: {unique_spks}")
    
    aligner = TranscriptAligner()
    aligned = aligner.align(raw_segments_dicts, diar_turns)
    print(f"Total aligned statements: {len(aligned)}")
    for i, t in enumerate(aligned, 1):
        txt = t["text"].strip()
        print(f"{i:02d}. [{t['start']:06.2f} - {t['end']:06.2f}] {t['speaker_label']}: {txt}")

if __name__ == "__main__":
    test_alignment()
