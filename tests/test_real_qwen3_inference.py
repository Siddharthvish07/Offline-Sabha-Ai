"""
Sabha AI - Real Qwen3:4B Local Inference Verification Test
Strictly verifies:
1. Local Ollama daemon reachable on http://127.0.0.1:11434
2. qwen3:4b is present in installed models
3. Real inference request completes with 'REAL QWEN3 LOCAL INFERENCE' status
4. Real meeting intelligence generation (Summary, Decisions, Action Items, Deadlines, MOM)
5. Complete transcript preservation and speaker/timestamp traceability
6. Audit trail verification in SQLite database
"""

import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database import init_db
from app.database.connection import SessionLocal
from app.database.schema import AuditLog
from app.services.local_llm import local_llm_service
from app.services.model_manager import model_manager
from app.services.system_health import system_health_service

def test_real_qwen3_4b_inference():
    print("=" * 80)
    print("SABHA AI - REAL QWEN3:4B LOCAL INFERENCE TEST")
    print("=" * 80)

    # 1. Inspect Ollama installation and tags
    print("\n[STEP 1] Checking Ollama reachability at http://127.0.0.1:11434...")
    ollama_info = model_manager.detect_ollama_installation()
    print(f"  Service running: {ollama_info['service_running']}")
    print(f"  Installed models: {ollama_info['installed_models']}")
    assert ollama_info["service_running"], "Ollama daemon is not reachable on 127.0.0.1:11434"
    assert any("qwen3:4b" == m or "qwen3:4b" in m for m in ollama_info["installed_models"]), (
        f"qwen3:4b not found in installed models: {ollama_info['installed_models']}"
    )
    print("  [PASS] Ollama reachable and qwen3:4b detected.")

    # 2. Execute test_real_qwen_inference("qwen3:4b")
    print("\n[STEP 2] Executing live test_real_qwen_inference('qwen3:4b')...")
    test_res = local_llm_service.test_real_qwen_inference("qwen3:4b")
    print(f"  Success: {test_res['success']}")
    print(f"  Status: {test_res['status']}")
    print(f"  Response: {test_res.get('response')}")
    print(f"  Latency: {test_res.get('latency_ms')} ms")
    assert test_res["success"] is True, f"Inference failed: {test_res}"
    assert test_res["status"] == "REAL QWEN3 LOCAL INFERENCE", f"Status mismatch: {test_res['status']}"
    print("  [PASS] Real Qwen3:4b inference succeeded with status 'REAL QWEN3 LOCAL INFERENCE'.")

    # 3. Model Identity verification
    print("\n[STEP 3] Inspecting model identity...")
    ident = local_llm_service.get_model_identity("qwen3:4b")
    print(f"  Family: {ident['model_family']}")
    print(f"  Tag: {ident['model_tag']}")
    print(f"  Parameters: {ident['parameter_size']}")
    print(f"  Quantization: {ident['quantization']}")
    print(f"  Digest: {ident['model_digest']}")
    assert ident["model_family"] == "Qwen3", f"Expected Qwen3, got {ident['model_family']}"
    assert ident["is_qwen3"] is True
    assert ident["is_qwen25"] is False
    print("  [PASS] Model identity strictly verified as Qwen3.")

    # 4. Generate structured intelligence on sample meeting dialogue
    print("\n[STEP 4] Executing full generate_intelligence pipeline on sample dialogue...")
    sample_turns = [
        {
            "id": "seg_001",
            "speaker_label": "Speaker 1",
            "start": 0.0,
            "end": 8.5,
            "text": "Good morning team. We need to approve the cloud infrastructure migration budget today.",
            "source_segment_ids": ["seg_001"]
        },
        {
            "id": "seg_002",
            "speaker_label": "Speaker 2",
            "start": 9.0,
            "end": 18.0,
            "text": "I support this proposal. The total allocation is fifteen lakh rupees.",
            "source_segment_ids": ["seg_002"]
        },
        {
            "id": "seg_003",
            "speaker_label": "Speaker 1",
            "start": 18.5,
            "end": 30.0,
            "text": "The budget is approved. Speaker 2, please finalize the vendor procurement agreement by next Friday.",
            "source_segment_ids": ["seg_003"]
        }
    ]

    ai_result = local_llm_service.generate_intelligence(
        meeting_title="IT Procurement & Budget Review",
        speaker_turns=sample_turns,
        ai_engine="QWEN3",
        allow_fallback=False,
        expected_family="Qwen3"
    )

    print(f"  AI Engine: {ai_result['ai_engine']}")
    print(f"  Provenance Label: {ai_result['provenance_label']}")
    print(f"  Model Name: {ai_result['model_name']}")
    print(f"  Summary: {ai_result['summary'][:150]}...")
    print(f"  Key Points Count: {len(ai_result.get('key_points', []))}")
    print(f"  Decisions Count: {len(ai_result.get('decisions', []))}")
    print(f"  Action Items Count: {len(ai_result.get('action_items', []))}")
    print(f"  Deadlines Count: {len(ai_result.get('deadlines', []))}")

    assert ai_result["provenance_label"] == "REAL QWEN3 LOCAL INFERENCE"
    assert ai_result["ai_engine"] == "REAL QWEN3 LOCAL INFERENCE"
    assert len(ai_result["summary"]) > 20, "Summary was not properly generated"
    assert len(ai_result["decisions"]) >= 1, "At least one decision must be extracted"
    assert len(ai_result["action_items"]) >= 1, "At least one action item must be extracted"

    # Traceability checks
    for dec in ai_result["decisions"]:
        assert dec["speaker"] in ["Speaker 1", "Speaker 2"], f"Invalid speaker in decision: {dec}"
        assert dec["start_time"] >= 0.0, f"Invalid start time: {dec}"
        assert dec["provenance_label"] == "REAL QWEN3 LOCAL INFERENCE"
        assert dec["model_family"] == "Qwen3"
        print(f"  -> Decision verified: '{dec['text']}' by {dec['speaker']} at {dec['start_time']}s")

    for act in ai_result["action_items"]:
        assert act["assigned_speaker"] in ["Speaker 1", "Speaker 2"], f"Invalid assignee: {act}"
        assert act["provenance_label"] == "REAL QWEN3 LOCAL INFERENCE"
        print(f"  -> Action item verified: '{act['task']}' assigned to {act['assigned_speaker']} (Deadline: {act['deadline']})")

    print("  [PASS] Structured intelligence extracted and traceability verified.")

    # 5. Model Manager check_model test
    print("\n[STEP 5] Testing model_manager.check_model('qwen3')...")
    chk = model_manager.check_model("qwen3")
    print(f"  Status: {chk['status']}")
    print(f"  Message: {chk['message']}")
    print(f"  Model Tag: {chk['model_tag']}")
    assert chk["status"] == "REAL QWEN3 LOCAL INFERENCE", f"Unexpected check status: {chk['status']}"
    assert chk["model_tag"] == "qwen3:4b"
    print("  [PASS] check_model('qwen3') returned REAL QWEN3 LOCAL INFERENCE.")

    # 6. System health diagnostics check
    print("\n[STEP 6] Testing system_health_service.run_full_diagnostics()...")
    health = system_health_service.run_full_diagnostics()
    qwen_diag = next((d for d in health["diagnostics"] if d["test_key"] == "qwen"), None)
    assert qwen_diag is not None, "Qwen diagnostic entry missing"
    print(f"  Qwen Test Status: {qwen_diag['status']}")
    print(f"  Qwen Test Summary: {qwen_diag['summary']}")
    assert qwen_diag["status"] == "PASS", f"Qwen health status is {qwen_diag['status']}, expected PASS"
    print("  [PASS] System Health reports Qwen3 as PASS (REAL QWEN3 LOCAL INFERENCE).")

    # 7. Audit log verification
    print("\n[STEP 7] Verifying Audit Trail in SQLite database...")
    db = SessionLocal()
    recent_audits = db.query(AuditLog).order_by(AuditLog.timestamp.desc()).limit(10).all()
    qwen_events = [a for a in recent_audits if "QWEN3" in a.event_type]
    print(f"  Found {len(qwen_events)} recent Qwen3 audit events:")
    for ev in qwen_events[:5]:
        print(f"    - [{ev.timestamp}] {ev.event_type}: {ev.description}")
    db.close()
    assert len(qwen_events) > 0, "No Qwen3 audit events recorded in database!"
    print("  [PASS] Audit trail verified in database.")

    print("\n" + "=" * 80)
    print("ALL REAL QWEN3:4B LOCAL INFERENCE TESTS PASSED!")
    print("=" * 80)

if __name__ == "__main__":
    test_real_qwen3_4b_inference()
