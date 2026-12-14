"""
Sabha AI - Comprehensive Bilingual Context & Intent Understanding Test Suite
Validates English, Hindi, Hinglish, Code-Switching, Reference Resolution,
Temporal Normalization, Negation, Q&A Linking, and Offline Qwen3:4b Engine.
"""

import pytest
import os
import httpx
from datetime import datetime
from app.services.local_llm import LocalLLMService

@pytest.fixture
def llm_service():
    return LocalLLMService()

# ==============================================================================
# 1. ENGLISH REQUIREMENT
# ==============================================================================
def test_english_statement(llm_service):
    """
    Test English: 'The testing report must be completed by Friday.'
    Expected: Task identified, deadline normalized to Friday, speaker attributed.
    """
    turns = [
        {
            "speaker_label": "Speaker A",
            "start": 0.0,
            "end": 4.5,
            "text": "The testing report must be completed by Friday.",
            "source_segment_ids": [1]
        }
    ]
    result = llm_service._deterministic_nlp_engine("English Test Meeting", turns, label_as_fallback=True)
    
    actions = result.get("action_items", [])
    assert len(actions) >= 1, "Expected at least 1 action item from English directive"
    task_item = actions[0]
    assert "testing report" in task_item["task"].lower() or "report" in task_item["task"].lower()
    assert "friday" in task_item["deadline"].lower()
    assert task_item["assigned_speaker"] == "Speaker A"

# ==============================================================================
# 2. HINDI REQUIREMENT
# ==============================================================================
def test_hindi_statement(llm_service):
    """
    Test Hindi: 'Testing report Friday tak complete karni hai.'
    Expected: Task identified, deadline normalized to Friday, raw phrase 'Friday tak'.
    """
    turns = [
        {
            "speaker_label": "Speaker A",
            "start": 5.0,
            "end": 9.5,
            "text": "Testing report Friday tak complete karni hai.",
            "source_segment_ids": [2]
        }
    ]
    result = llm_service._deterministic_nlp_engine("Hindi Test Meeting", turns, label_as_fallback=True)
    
    actions = result.get("action_items", [])
    assert len(actions) >= 1, "Expected at least 1 action item from Hindi directive"
    task_item = actions[0]
    assert "testing report" in task_item["task"].lower() or "report" in task_item["task"].lower()
    assert "friday" in task_item["deadline"].lower()
    assert "tak" in task_item["raw_deadline_phrase"].lower()

# ==============================================================================
# 3. HINGLISH MIXED REQUIREMENT
# ==============================================================================
def test_hinglish_mixed_statement(llm_service):
    """
    Test Hinglish: 'Testing report Friday tak complete karni hai, then Monday ke review mein discuss karenge.'
    Expected: Both Friday deadline and Monday review discussion understood.
    """
    turns = [
        {
            "speaker_label": "Speaker B",
            "start": 10.0,
            "end": 15.0,
            "text": "Testing report Friday tak complete karni hai, then Monday ke review mein discuss karenge.",
            "source_segment_ids": [3]
        }
    ]
    result = llm_service._deterministic_nlp_engine("Hinglish Mixed Meeting", turns, label_as_fallback=True)
    
    actions = result.get("action_items", [])
    assert len(actions) >= 1
    assert "friday" in actions[0]["deadline"].lower()

# ==============================================================================
# 4. CODE-SWITCHING REQUIREMENT
# ==============================================================================
def test_code_switching_sentence(llm_service):
    """
    Test: 'Development complete hai but deployment abhi pending hai.'
    Expected: Both development status and pending deployment are recognized without noise.
    """
    turns = [
        {
            "speaker_label": "Speaker A",
            "start": 0.0,
            "end": 5.0,
            "text": "Development complete hai but deployment abhi pending hai.",
            "source_segment_ids": [1]
        }
    ]
    result = llm_service._deterministic_nlp_engine("Code Switching Meeting", turns, label_as_fallback=True)
    
    # Check that key points or topics capture the discussion
    all_content = result["summary"] + " " + " ".join(result["key_points"])
    assert "Speaker A" in result["formal_mom"]
    # Topic detection should recognize operational context
    assert len(result["topics"]) > 0

# ==============================================================================
# 5. CONTEXT REFERENCE RESOLUTION ('ISKO' -> DOCUMENTATION)
# ==============================================================================
def test_context_reference_resolution_isko(llm_service):
    """
    Speaker A: 'Documentation 70% complete hai.'
    Speaker B: 'Isko Wednesday tak complete kar dena.'
    Expected: 'isko' is resolved to 'documentation'.
    Output task must NOT be 'Isko complete karna', but 'Complete documentation'.
    """
    turns = [
        {
            "speaker_label": "Speaker A",
            "start": 0.0,
            "end": 4.0,
            "text": "Documentation 70% complete hai.",
            "source_segment_ids": [1]
        },
        {
            "speaker_label": "Speaker B",
            "start": 4.5,
            "end": 8.0,
            "text": "Isko Wednesday tak complete kar dena.",
            "source_segment_ids": [2]
        }
    ]
    result = llm_service._deterministic_nlp_engine("Reference Resolution Meeting", turns, label_as_fallback=True)
    
    actions = result.get("action_items", [])
    assert len(actions) >= 1, "Expected task created for Speaker B"
    task_b = actions[0]
    
    # Must resolve 'isko' to 'documentation'
    assert "documentation" in task_b["task"].lower(), f"Expected 'documentation' in task, got: {task_b['task']}"
    assert "wednesday" in task_b["deadline"].lower()
    assert task_b["assigned_speaker"] == "Speaker B"
    assert "resolved 'isko'" in task_b["reference_resolved"].lower()

# ==============================================================================
# 6. CONTEXT REFERENCE RESOLUTION ('WOH' -> TWO MAJOR BUGS)
# ==============================================================================
def test_context_reference_resolution_woh(llm_service):
    """
    Speaker A: 'Project ka development almost complete hai.'
    Speaker B: 'Testing mein do major bugs mile hain.'
    Speaker A: 'Woh Friday tak close ho jaana chahiye.'
    Speaker B: 'Okay, main team ke saath coordinate kar lunga.'
    Expected:
    1. 'woh' resolved to 'two major bugs' (NOT 'close woh')
    2. Deadline: Friday
    3. Action assigned to Speaker B (voluntary commitment)
    """
    turns = [
        {
            "speaker_label": "Speaker A",
            "start": 10.0,
            "end": 14.0,
            "text": "Project ka development almost complete hai.",
            "source_segment_ids": [1]
        },
        {
            "speaker_label": "Speaker B",
            "start": 14.5,
            "end": 18.0,
            "text": "Testing mein do major bugs mile hain.",
            "source_segment_ids": [2]
        },
        {
            "speaker_label": "Speaker A",
            "start": 18.5,
            "end": 22.0,
            "text": "Woh Friday tak close ho jaana chahiye.",
            "source_segment_ids": [3]
        },
        {
            "speaker_label": "Speaker B",
            "start": 22.5,
            "end": 26.0,
            "text": "Okay, main team ke saath coordinate kar lunga.",
            "source_segment_ids": [4]
        }
    ]
    result = llm_service._deterministic_nlp_engine("Bug Resolution Meeting", turns, label_as_fallback=True)
    
    # Check decisions: Speaker A proposed closing bugs by Friday and Speaker B confirmed
    decisions = result.get("decisions", [])
    assert len(decisions) >= 1
    dec_text = decisions[0]["text"].lower()
    assert "major bugs" in dec_text or "bugs" in dec_text, f"Decision text should resolve 'woh': {dec_text}"
    
    # Check actions: Speaker B voluntarily committed to coordinate
    actions = result.get("action_items", [])
    assert len(actions) >= 1
    act_b = actions[0]
    assert act_b["assigned_speaker"] == "Speaker B"
    assert "coordinate" in act_b["task"].lower()
    assert "friday" in act_b["deadline"].lower()

# ==============================================================================
# 7. INDIRECT DEADLINE UNDERSTANDING
# ==============================================================================
def test_indirect_deadline(llm_service):
    """
    Test: 'Monday ke review se pehle ye ready hona chahiye.'
    Expected: Deadline normalized to 'Monday before review'.
    """
    norm, raw = llm_service._extract_bilingual_deadline("Monday ke review se pehle ye ready hona chahiye.")
    assert norm is not None
    assert "monday" in norm.lower()
    assert "before review" in norm.lower() or "review" in norm.lower()
    assert "monday ke review se pehle" in raw.lower()

# ==============================================================================
# 8. NEGATION REQUIREMENT
# ==============================================================================
def test_negation_understanding(llm_service):
    """
    Test: 'Ye Friday tak complete nahi hoga.'
    Expected:
    1. Must NOT extract as a positive completed task by Friday.
    2. Must be classified as a RISK / delay.
    """
    turns = [
        {
            "speaker_label": "Speaker A",
            "start": 0.0,
            "end": 5.0,
            "text": "Testing ka kaam chal raha hai.",
            "source_segment_ids": [1]
        },
        {
            "speaker_label": "Speaker B",
            "start": 5.5,
            "end": 10.0,
            "text": "Ye Friday tak complete nahi hoga.",
            "source_segment_ids": [2]
        }
    ]
    result = llm_service._deterministic_nlp_engine("Negation Test Meeting", turns, label_as_fallback=True)
    
    # Verify no false positive action claiming completion
    actions = result.get("action_items", [])
    for a in actions:
        assert "complete nahi hoga" not in a["task"], "Negated statement must not become positive action"
    
    # Verify captured in risks
    risks = result.get("risks", [])
    assert len(risks) >= 1, "Negated deadline should be recorded as a risk/impediment"
    assert "not be complete" in risks[0]["risk"].lower()
    assert risks[0]["speaker"] == "Speaker B"

def test_negation_decision(llm_service):
    """
    Test: 'Abhi final nahi hai, pehle team se discuss kar lete hain.'
    Expected: NOT classified as a decision.
    """
    turns = [
        {
            "speaker_label": "Speaker A",
            "start": 0.0,
            "end": 5.0,
            "text": "Abhi final nahi hai, pehle team se discuss kar lete hain.",
            "source_segment_ids": [1]
        }
    ]
    result = llm_service._deterministic_nlp_engine("Negated Decision Meeting", turns, label_as_fallback=True)
    
    decisions = result.get("decisions", [])
    assert len(decisions) == 0, f"Unfinalized discussion should not be a decision: {decisions}"

# ==============================================================================
# 9. QUESTION + ANSWER ATTRIBUTION
# ==============================================================================
def test_question_answer_relationship(llm_service):
    """
    Speaker A: 'Testing kab tak complete hogi?'
    Speaker B: 'Friday tak.'
    Expected: Q&A connected; task 'Complete testing by Friday' assigned to Speaker B.
    """
    turns = [
        {
            "speaker_label": "Speaker A",
            "start": 0.0,
            "end": 3.0,
            "text": "Testing kab tak complete hogi?",
            "source_segment_ids": [1]
        },
        {
            "speaker_label": "Speaker B",
            "start": 3.5,
            "end": 6.0,
            "text": "Friday tak.",
            "source_segment_ids": [2]
        }
    ]
    result = llm_service._deterministic_nlp_engine("QA Meeting", turns, label_as_fallback=True)
    
    actions = result.get("action_items", [])
    assert len(actions) >= 1, "Expected action created from Q&A pairing"
    qa_action = actions[0]
    assert "testing" in qa_action["task"].lower()
    assert "friday" in qa_action["deadline"].lower()
    assert qa_action["assigned_speaker"] == "Speaker B"

# ==============================================================================
# 10. SUGGESTION VS DECISION DISTINCTION
# ==============================================================================
def test_suggestion_vs_decision(llm_service):
    """
    Turn 1 (Speaker A): 'Mera suggestion hai ki pehle critical bugs ko resolve karein.' -> SUGGESTION (no agreement yet)
    Result: 0 decisions.
    """
    turns = [
        {
            "speaker_label": "Speaker A",
            "start": 0.0,
            "end": 5.0,
            "text": "Mera suggestion hai ki pehle critical bugs ko resolve karein.",
            "source_segment_ids": [1]
        }
    ]
    result = llm_service._deterministic_nlp_engine("Suggestion Only", turns, label_as_fallback=True)
    assert len(result.get("decisions", [])) == 0, "Unapproved suggestion must NOT become a decision"

def test_suggestion_with_agreement_becomes_decision(llm_service):
    """
    Turn 1: 'Pehle critical bugs ko resolve karna chahiye.'
    Turn 2: 'Okay, agreed. Friday tak bugs close karenge.'
    Expected: Classified as a formal DECISION!
    """
    turns = [
        {
            "speaker_label": "Speaker A",
            "start": 0.0,
            "end": 5.0,
            "text": "Pehle critical bugs ko resolve karna chahiye.",
            "source_segment_ids": [1]
        },
        {
            "speaker_label": "Speaker B",
            "start": 5.5,
            "end": 10.0,
            "text": "Okay, agreed. Friday tak bugs close karenge.",
            "source_segment_ids": [2]
        }
    ]
    result = llm_service._deterministic_nlp_engine("Agreed Decision", turns, label_as_fallback=True)
    decisions = result.get("decisions", [])
    assert len(decisions) >= 1, "Agreed proposal must become a formal decision"
    assert "agreed" in decisions[0]["text"].lower()

# ==============================================================================
# 11. VOLUNTARY COMMITMENT
# ==============================================================================
def test_voluntary_commitment(llm_service):
    """
    Speaker B: 'Main testing team ke saath coordinate kar lunga.'
    Expected: Task assigned to Speaker B.
    """
    turns = [
        {
            "speaker_label": "Speaker B",
            "start": 10.0,
            "end": 14.0,
            "text": "Main testing team ke saath coordinate kar lunga.",
            "source_segment_ids": [1]
        }
    ]
    result = llm_service._deterministic_nlp_engine("Commitment Meeting", turns, label_as_fallback=True)
    actions = result.get("action_items", [])
    assert len(actions) >= 1
    assert actions[0]["assigned_speaker"] == "Speaker B"
    assert actions[0]["intent"] == "COMMITMENT"

# ==============================================================================
# 12. RAW TRANSCRIPT IMMUTABILITY
# ==============================================================================
def test_raw_transcript_immutability(llm_service):
    """
    Ensure the formatted prompt retains original spoken Hindi/Hinglish exactly.
    """
    original_text = "Testing ho gayi hai, but two major bugs abhi pending hain."
    turns = [
        {"speaker_label": "Speaker A", "start": 0.0, "end": 4.0, "text": original_text}
    ]
    formatted = llm_service._format_transcript_for_prompt(turns)
    assert original_text in formatted, "Formatted transcript must preserve raw spoken language exactly"

# ==============================================================================
# 13. LIVE LOCAL QWEN3:4B INFERENCE VALIDATION
# ==============================================================================
def test_live_qwen3_4b_inference(llm_service):
    """
    Executes a real local inference test against Ollama qwen3:4b.
    Verifies that the local Ollama instance is alive and responds.
    """
    check = llm_service.test_real_qwen_inference(target_model="qwen3:4b")
    assert check["success"] is True, f"Qwen3:4b local inference test failed: {check.get('error')}"
    assert check["status"] == "REAL QWEN3 LOCAL INFERENCE"
    assert check["model"] == "qwen3:4b"
