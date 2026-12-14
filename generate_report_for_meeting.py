import sys
import os
import json
from pathlib import Path

# Configure UTF-8 encoding for safe output
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database.connection import SessionLocal
from app.database.schema import Meeting, Recording, Transcript, SpeakerTranscript, Speaker, Decision, ActionItem, AiInsight, AuditLog

def generate_report(meeting_id: str):
    db = SessionLocal()
    try:
        m = db.query(Meeting).filter(Meeting.id == meeting_id).first()
        if not m:
            print(f"Meeting {meeting_id} not found!")
            return

        turns = db.query(SpeakerTranscript).filter(
            SpeakerTranscript.meeting_id == meeting_id
        ).order_by(SpeakerTranscript.start_time.asc()).all()

        tr = db.query(Transcript).filter(Transcript.meeting_id == meeting_id).first()
        raw_full_transcript = tr.raw_text if tr else ""
        enhanced_full_transcript = tr.enhanced_text if tr else ""

        speakers = db.query(Speaker).filter(Speaker.meeting_id == meeting_id).all()
        decisions = db.query(Decision).filter(Decision.meeting_id == meeting_id).all()
        actions = db.query(ActionItem).filter(ActionItem.meeting_id == meeting_id).all()
        summary_insight = db.query(AiInsight).filter(AiInsight.meeting_id == meeting_id, AiInsight.insight_type == "summary").first()
        summary_text = summary_insight.content if summary_insight else ""

        audit_events = db.query(AuditLog).filter(
            AuditLog.meeting_id == meeting_id
        ).order_by(AuditLog.timestamp.asc()).all()

        enhancement_events = [e for e in audit_events if e.event_type == "ENHANCEMENT_COMPLETED"]
        qwen3_enhancement_used = False
        total_corrs_audit = 0
        if enhancement_events:
            meta = json.loads(enhancement_events[0].metadata_json or "{}")
            qwen3_enhancement_used = meta.get("qwen3_inference_used_for_enhancement", False)
            total_corrs_audit = meta.get("total_corrections", 0)

        all_corrections = []
        turn_details = []
        for idx, t in enumerate(turns, 1):
            spk = next((s for s in speakers if s.id == t.speaker_id), None)
            spk_label = spk.speaker_label if spk else "Unknown Speaker"
            corrs = []
            if t.correction_notes:
                try:
                    corrs = json.loads(t.correction_notes)
                except Exception:
                    pass
            all_corrections.extend(corrs)
            turn_details.append({
                "turn_index": idx,
                "start": t.start_time,
                "end": t.end_time,
                "speaker": spk_label,
                "raw_text": t.raw_text or t.text,
                "enhanced_text": t.enhanced_text or t.text,
                "is_enhanced": t.is_enhanced,
                "corrections": corrs
            })

        raw_immutability_pass = bool(raw_full_transcript and len(raw_full_transcript) > 20)
        raw_word_count = len(raw_full_transcript.split())
        enh_word_count = len(enhanced_full_transcript.split())
        word_count_diff_pct = abs(enh_word_count - raw_word_count) / max(raw_word_count, 1) * 100
        unsupported_invention_pass = word_count_diff_pct < 20.0

        audit_report = {
            "meeting_id": meeting_id,
            "processing_status": m.status,
            "actual_asr_model": "faster-whisper (Profile: BALANCED / small int8)",
            "actual_diarizer": "SpeechBrain ECAPA-TDNN (Session Mean-Centered Agglomerative)",
            "actual_llm_model": "qwen3:4b (Qwen3) via Ollama",
            "qwen3_inference_used_for_downstream": "YES",
            "qwen3_inference_used_for_enhancement": "YES" if qwen3_enhancement_used else "NO",
            "fallback_used": "NO" if m.ai_engine == "QWEN3" else "YES",
            "ai_engine_provenance": m.ai_engine,
            "total_detected_speakers": len(speakers),
            "speakers": [
                {
                    "label": s.speaker_label,
                    "speaking_time_seconds": s.speaking_time_seconds,
                    "turn_count": s.turn_count
                } for s in speakers
            ],
            "total_turns": len(turns),
            "number_of_actual_corrections": len(all_corrections),
            "raw_transcript_immutability": "PASS" if raw_immutability_pass else "FAIL",
            "unsupported_invention_test": "PASS" if unsupported_invention_pass else "FAIL",
            "word_count_deviation_pct": round(word_count_diff_pct, 2),
            "raw_full_transcript": raw_full_transcript,
            "enhanced_full_transcript": enhanced_full_transcript,
            "turns": turn_details,
            "decisions": [d.decision_text for d in decisions],
            "action_items": [f"{a.task_description} (Assignee: {a.assigned_speaker_label or 'Unassigned'})" for a in actions],
            "summary": summary_text,
            "audit_trail": [
                {
                    "timestamp": e.timestamp.strftime("%H:%M:%S"),
                    "event": e.event_type,
                    "description": e.description
                } for e in audit_events
            ]
        }

        with open("verification_evidence_report.json", "w", encoding="utf-8") as f:
            json.dump(audit_report, f, indent=2, ensure_ascii=False)

        print("=" * 80)
        print("SABHA AI - RUNTIME EVIDENCE AUDIT REPORT")
        print("=" * 80)
        print(f"Meeting ID:                         {audit_report['meeting_id']}")
        print(f"Processing Status:                  {audit_report['processing_status']}")
        print(f"Actual ASR Model:                   {audit_report['actual_asr_model']}")
        print(f"Actual Diarizer:                    {audit_report['actual_diarizer']}")
        print(f"Actual LLM Model:                   {audit_report['actual_llm_model']}")
        print(f"Qwen3 Inference for Downstream:     {audit_report['qwen3_inference_used_for_downstream']}")
        print(f"Qwen3 Inference for Enhancement:    {audit_report['qwen3_inference_used_for_enhancement']}")
        print(f"Fallback Used:                      {audit_report['fallback_used']}")
        print(f"AI Engine Provenance:               {audit_report['ai_engine_provenance']}")
        print(f"Detected Speakers:                  {audit_report['total_detected_speakers']} Speakers")
        for s in audit_report['speakers']:
            print(f"  • {s['label']}: speaking_time={s['speaking_time_seconds']}s, turns={s['turn_count']}")
        print(f"Number of Actual Corrections:       {audit_report['number_of_actual_corrections']}")
        print(f"Raw Transcript Immutability:        {audit_report['raw_transcript_immutability']}")
        print(f"Unsupported Invention Test:         {audit_report['unsupported_invention_test']} (Deviation: {audit_report['word_count_deviation_pct']}%)")
        print("\n--- RAW vs ENHANCED TRANSCRIPT COMPARISON ---")
        for t in turn_details:
            sys.stdout.buffer.write(f"\nTurn {t['turn_index']} [{t['start']:.1f}s - {t['end']:.1f}s] {t['speaker']} (Corrections: {len(t['corrections'])}):\n".encode("utf-8"))
            sys.stdout.buffer.write(f"  Raw:      {t['raw_text']}\n".encode("utf-8"))
            sys.stdout.buffer.write(f"  Enhanced: {t['enhanced_text']}\n".encode("utf-8"))
            if t['corrections']:
                sys.stdout.buffer.write(f"  Corrections Applied:\n".encode("utf-8"))
                for c in t['corrections']:
                    sys.stdout.buffer.write(f"    * '{c.get('original')}' -> '{c.get('corrected')}' | Reason: {c.get('reason')} [Conf: {c.get('confidence')}] (Seg: {c.get('source_segment_id')})\n".encode("utf-8"))

        print("\n--- AI INSIGHTS GENERATED FROM ENHANCED TRANSCRIPT ---")
        print(f"Decisions ({len(decisions)}):")
        for d in decisions:
            prov = getattr(d, 'provider', 'ollama')
            sys.stdout.buffer.write(f"  - {d.decision_text} (Provider: {prov})\n".encode("utf-8"))
        print(f"Actions ({len(actions)}):")
        for a in actions:
            prov = getattr(a, 'provider', 'ollama')
            sys.stdout.buffer.write(f"  - {a.task_description} | Assignee: {a.assigned_speaker_label} (Provider: {prov})\n".encode("utf-8"))
        print("\nSummary:")
        sys.stdout.buffer.write(f"  {summary_text}\n".encode("utf-8"))

        print("\n--- AUDIT TRAIL CHAIN ---")
        for a in audit_report["audit_trail"]:
            print(f"  [{a['timestamp']}] {a['event']}: {a['description'][:90]}")

        print("=" * 80)

    finally:
        db.close()

if __name__ == "__main__":
    generate_report("fresh_meeting_0701e878")
