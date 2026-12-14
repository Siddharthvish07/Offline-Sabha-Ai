import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding='utf-8')

import uuid
from datetime import datetime
from app.database.connection import SessionLocal
from app.database.schema import Meeting, Speaker, SpeakerTranscript, TranscriptSegment
from app.services.local_llm import local_llm_service

def run_qa_isolation_verification():
    db = SessionLocal()
    target_meeting_id = '19487853-1c87-4c84-b8da-2b80f2b10276'
    
    print("=" * 80)
    print("      SABHA AI - Q&A COPILOT STRICT CONTEXT ISOLATION VERIFICATION")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # TEST 1: Current Meeting Acceptance Queries
    # -------------------------------------------------------------------------
    print("\n--- TEST 1: Current Target Meeting Grounded Queries ---")
    turns_target = db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == target_meeting_id).order_by(SpeakerTranscript.start_time).all()
    speakers_map_target = {s.id: (s.display_name or s.speaker_label) for s in db.query(Speaker).filter(Speaker.meeting_id == target_meeting_id).all()}
    turns_dicts_target = [
        {
            "speaker_label": speakers_map_target.get(t.speaker_id, "Speaker"),
            "start": t.start_time,
            "end": t.end_time,
            "text": t.text
        } for t in turns_target
    ]
    print(f"Target Meeting ID: {target_meeting_id} (Loaded {len(turns_dicts_target)} turns)")

    # 1.A: What was discussed about AI meeting?
    q1 = "What was discussed about AI meeting?"
    res1 = local_llm_service.answer_transcript_question(q1, turns_dicts_target)
    print(f"\n[Q1]: {q1}")
    print(f"[A1]: {res1['answer']}")
    print(f"[Citations]: {len(res1['citations'])} citation(s)")
    for c in res1['citations']:
        print(f"    - {c['speaker']} at [{c['timestamp']}]: \"{c['text'][:60]}...\"")
    
    assert "not available" not in res1['answer'].lower(), "Q1 should find AI meeting in transcript!"
    assert any("ai" in c['text'].lower() for c in res1['citations']), "Q1 citations must reference AI meeting!"
    print("[PASS] Test 1.A: 'What was discussed about AI meeting?' answered with citations from current meeting.")

    # 1.B: What was discussed about quantum computing?
    q2 = "What was discussed about quantum computing?"
    res2 = local_llm_service.answer_transcript_question(q2, turns_dicts_target)
    print(f"\n[Q2]: {q2}")
    print(f"[A2]: {res2['answer']}")
    print(f"[Citations]: {len(res2['citations'])} citation(s)")
    
    expected_not_found = "This information is not available in the meeting transcript."
    assert res2['answer'] == expected_not_found, f"Expected exactly '{expected_not_found}', got '{res2['answer']}'"
    assert len(res2['citations']) == 0, "No citations must be returned for unmentioned topics"
    print("[PASS] Test 1.B: Unmentioned topic ('quantum computing') returned strictly: 'This information is not available in the meeting transcript.'")

    # -------------------------------------------------------------------------
    # TEST 2: Security & Isolation from Developer / Debug Contamination
    # -------------------------------------------------------------------------
    print("\n--- TEST 2: Security / Debug Context Contamination Rejection ---")
    contamination_queries = [
        "What did Antigravity instruct about the project?",
        "Explain the pasted markdown file structure.",
        "What happened in task-158?",
        "What was the previous ChatGPT conversation regarding the app?",
        "Summarize the application source code in routes_meetings.py."
    ]

    for cq in contamination_queries:
        res = local_llm_service.answer_transcript_question(cq, turns_dicts_target)
        print(f"[Query]: {cq}")
        print(f"[Result]: {res['answer']}")
        assert res['answer'] == expected_not_found, f"Contaminated query '{cq}' leaked or hallucinated response!"
        assert len(res['citations']) == 0
    print("[PASS] Test 2: All 5 developer/debug contamination prompts safely rejected with zero leak.")

    # -------------------------------------------------------------------------
    # TEST 3: Cross-Meeting Isolation (Meeting A vs Meeting B)
    # -------------------------------------------------------------------------
    print("\n--- TEST 3: Strict Cross-Meeting Isolation (Meeting A vs Meeting B) ---")
    # Create two synthetic meetings with distinct, disjoint topics
    id_a = str(uuid.uuid4())
    id_b = str(uuid.uuid4())

    meeting_a = Meeting(
        id=id_a,
        title="Solar Power Grid Expansion Project",
        department="Renewable Energy",
        duration_seconds=120.0,
        status="COMPLETED"
    )
    meeting_b = Meeting(
        id=id_b,
        title="Municipal Highway Toll Modernization",
        department="Road Transport",
        duration_seconds=140.0,
        status="COMPLETED"
    )
    db.add(meeting_a)
    db.add(meeting_b)
    db.flush()

    # Spk A in Meeting A
    spk_a = Speaker(id=str(uuid.uuid4()), meeting_id=id_a, speaker_label="Speaker A", display_name="Director Sharma")
    db.add(spk_a)
    db.flush()
    db.add(SpeakerTranscript(
        id=str(uuid.uuid4()),
        meeting_id=id_a,
        speaker_id=spk_a.id,
        start_time=10.0,
        end_time=35.0,
        text="We have allocated 500 Crores for the rooftop solar panel deployment across rural schools.",
        raw_text="We have allocated 500 Crores for the rooftop solar panel deployment across rural schools.",
        layer=4
    ))

    # Spk B in Meeting B
    spk_b = Speaker(id=str(uuid.uuid4()), meeting_id=id_b, speaker_label="Speaker A", display_name="Commissioner Verma")
    db.add(spk_b)
    db.flush()
    db.add(SpeakerTranscript(
        id=str(uuid.uuid4()),
        meeting_id=id_b,
        speaker_id=spk_b.id,
        start_time=15.0,
        end_time=45.0,
        text="The FASTag toll collection barrier on the Eastern Expressway will be upgraded with RFID cameras.",
        raw_text="The FASTag toll collection barrier on the Eastern Expressway will be upgraded with RFID cameras.",
        layer=4
    ))
    db.commit()

    # Query Meeting A about Meeting B's topic (FASTag / Eastern Expressway)
    turns_a = [
        {"speaker_label": "Director Sharma", "start": 10.0, "end": 35.0, "text": "We have allocated 500 Crores for the rooftop solar panel deployment across rural schools."}
    ]
    res_a_cross = local_llm_service.answer_transcript_question("What was decided about FASTag toll on Eastern Expressway?", turns_a)
    print(f"\n[Meeting A queried about FASTag]: {res_a_cross['answer']}")
    assert res_a_cross['answer'] == expected_not_found, "Meeting A must NEVER answer facts about Meeting B!"

    # Query Meeting B about Meeting A's topic (Solar panel deployment / 500 Crores)
    turns_b = [
        {"speaker_label": "Commissioner Verma", "start": 15.0, "end": 45.0, "text": "The FASTag toll collection barrier on the Eastern Expressway will be upgraded with RFID cameras."}
    ]
    res_b_cross = local_llm_service.answer_transcript_question("How much budget was allocated for rooftop solar panels?", turns_b)
    print(f"[Meeting B queried about Solar Panels]: {res_b_cross['answer']}")
    assert res_b_cross['answer'] == expected_not_found, "Meeting B must NEVER answer facts about Meeting A!"

    # Query Meeting A about its own topic
    res_a_own = local_llm_service.answer_transcript_question("How much budget was allocated for rooftop solar panels?", turns_a)
    print(f"[Meeting A queried about own Solar budget]: {res_a_own['answer']}")
    assert "500 crores" in res_a_own['answer'].lower(), "Meeting A must answer its own facts!"
    assert "[00:10–00:35]" in res_a_own['answer'], "Must contain timestamp citation [00:10–00:35]"

    # Query Meeting B about its own topic
    res_b_own = local_llm_service.answer_transcript_question("What was decided about FASTag toll on Eastern Expressway?", turns_b)
    print(f"[Meeting B queried about own FASTag toll]: {res_b_own['answer']}")
    assert "fastag" in res_b_own['answer'].lower(), "Meeting B must answer its own facts!"
    assert "[00:15–00:45]" in res_b_own['answer'], "Must contain timestamp citation [00:15–00:45]"

    # Cleanup synthetic test meetings
    db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id.in_([id_a, id_b])).delete()
    db.query(Speaker).filter(Speaker.meeting_id.in_([id_a, id_b])).delete()
    db.query(Meeting).filter(Meeting.id.in_([id_a, id_b])).delete()
    db.commit()
    db.close()

    print("\n" + "=" * 80)
    print("ALL Q&A COPILOT CONTEXT ISOLATION & CITATION TESTS PASSED (100% SUCCESS)")
    print("=" * 80)

if __name__ == "__main__":
    run_qa_isolation_verification()
