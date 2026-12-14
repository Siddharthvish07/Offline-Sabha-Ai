import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding='utf-8')

import json
import uuid
from app.database.connection import SessionLocal
from app.database.schema import Meeting, Speaker, SpeakerSegment, SpeakerTranscript, TranscriptSegment, Transcript
from app.services.speaker_diarizer import SpeakerDiarizer
from app.services.transcript_aligner import TranscriptAligner
from app.services.transcript_enhancer import ContextualTranscriptEnhancer

def reprocess(meeting_id: str):
    db = SessionLocal()
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        print(f"Meeting {meeting_id} not found!")
        db.close()
        return

    audio_path = Path(meeting.recording.file_path) if meeting.recording else Path(f"storage/recordings/{meeting_id}.wav")
    print(f"==================================================")
    print(f"Reprocessing Meeting: {meeting.title} ({meeting_id})")
    print(f"Audio Path: {audio_path}")
    print(f"==================================================")

    segments = db.query(TranscriptSegment).filter(TranscriptSegment.meeting_id == meeting_id).order_by(TranscriptSegment.start_time).all()
    print(f"Raw Transcript segments in DB: {len(segments)}")
    raw_segments_dicts = [
        {"id": s.id, "start": s.start_time, "end": s.end_time, "text": s.text, "words_json": s.words_json}
        for s in segments
    ]

    # 1. Speaker Diarization
    diarizer = SpeakerDiarizer()
    diar_segments = diarizer.diarize(
        audio_path=audio_path,
        known_transcript_segments=raw_segments_dicts
    )
    print(f"Diarized segments: {len(diar_segments)}")
    speaker_labels = sorted(list(set(d["speaker_label"] for d in diar_segments)))
    print(f"Distinct speakers detected: {speaker_labels}")

    # 2. Transcript Alignment
    aligner = TranscriptAligner()
    aligned_turns = aligner.align(
        transcript_segments=raw_segments_dicts,
        diarization_segments=diar_segments
    )
    print(f"Aligned turns: {len(aligned_turns)}")

    # 3. Contextual Transcript Enhancement (Hindi/English/Hinglish phonetic correction)
    enhancer = ContextualTranscriptEnhancer()
    enhancement_res = enhancer.enhance_speaker_turns(
        speaker_turns=aligned_turns,
        meeting_title=meeting.title or "",
        language=meeting.language_code
    )
    enhanced_turns = enhancement_res["enhanced_turns"]

    # 4. Clean old speaker entities
    db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).delete()
    db.query(SpeakerSegment).filter(SpeakerSegment.meeting_id == meeting_id).delete()
    db.query(Speaker).filter(Speaker.meeting_id == meeting_id).delete()
    db.commit()

    # 5. Persist Speakers
    speaker_entity_map = {}
    for label in speaker_labels:
        seg_match = next((d for d in diar_segments if d.get("speaker_label") == label), None)
        cluster_id = (seg_match.get("speaker_cluster_id") if seg_match else None) or f"{meeting_id[:8]}_{label.lower().replace(' ', '_')}"
        spk = Speaker(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            speaker_label=label,
            display_name=label,
            speaker_cluster_id=cluster_id,
            confidence=1.0,
            verification_status="DIARIZED"
        )
        db.add(spk)
        db.flush()
        speaker_entity_map[label] = spk

    # 6. Persist Speaker Segments
    for d in diar_segments:
        spk_obj = speaker_entity_map.get(d["speaker_label"])
        if spk_obj:
            spk_seg = SpeakerSegment(
                id=str(uuid.uuid4()),
                meeting_id=meeting_id,
                speaker_id=spk_obj.id,
                start_time=d["start"],
                end_time=d["end"],
                confidence=d.get("confidence", 1.0)
            )
            db.add(spk_seg)

    # 7. Persist Speaker Transcripts
    for turn in enhanced_turns:
        spk_obj = speaker_entity_map.get(turn["speaker_label"])
        spk_id = spk_obj.id if spk_obj else speaker_entity_map[speaker_labels[0]].id
        
        corr_notes = json.dumps(turn.get("corrections", [])) if turn.get("corrections") else None
        s_trans = SpeakerTranscript(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            speaker_id=spk_id,
            transcript_segment_id=turn.get("source_segment_ids", [None])[0] if turn.get("source_segment_ids") else None,
            start_time=turn["start"],
            end_time=turn["end"],
            text=turn["text"],
            raw_text=turn.get("raw_text", turn["text"]),
            enhanced_text=turn.get("enhanced_text", turn["text"]),
            is_enhanced=turn.get("is_enhanced", False),
            correction_notes=corr_notes,
            layer=4
        )
        db.add(s_trans)

    # Update Transcript enhanced_text
    trans_record = db.query(Transcript).filter(Transcript.meeting_id == meeting_id).first()
    if trans_record:
        trans_record.enhanced_text = enhancement_res.get("full_enhanced_text")

    db.commit()
    print(f"SUCCESS! Database updated for meeting {meeting_id}.")

    # Query and display result
    transcripts = db.query(SpeakerTranscript, Speaker).join(
        Speaker, SpeakerTranscript.speaker_id == Speaker.id
    ).filter(SpeakerTranscript.meeting_id == meeting_id).order_by(SpeakerTranscript.start_time).all()

    print(f"\n--- Verified SpeakerTranscripts ({len(transcripts)} turns) ---")
    for idx, (t, s) in enumerate(transcripts, 1):
        enhanced_flag = " [ENHANCED]" if t.is_enhanced else ""
        print(f"{idx:02d}. [{t.start_time:06.2f} - {t.end_time:06.2f}] {s.speaker_label}{enhanced_flag}: {t.text}")
        if t.correction_notes:
            notes = json.loads(t.correction_notes)
            for n in notes:
                print(f"     -> Correction: '{n.get('original')}' => '{n.get('corrected')}' ({n.get('reason')})")

    db.close()

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "31ee6e5c-44f7-4f9a-9b9f-1fc3c9d70b03"
    reprocess(target)
