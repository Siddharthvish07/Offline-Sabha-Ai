"""
Sabha AI - Insights & Human Verification API Routes
Implements government-grade human-in-the-loop verification ([Accept], [Edit], [Reject])
and strict traceability linking every AI proposition to source timestamps and speakers.
"""

from datetime import datetime
from typing import Optional, List
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.database.schema import Decision, ActionItem, Deadline, Meeting
from app.core.audit import AuditService

router = APIRouter(prefix="/api/insights", tags=["Insights & Human Verification"])

class VerifyDecisionRequest(BaseModel):
    action: str  # ACCEPT, EDIT, REJECT
    final_text: Optional[str] = None
    verified_by: str = "OFFLINE_OFFICER"

class VerifyActionItemRequest(BaseModel):
    action: str  # ACCEPT, EDIT, REJECT
    updated_task: Optional[str] = None
    updated_assignee: Optional[str] = None
    updated_deadline: Optional[str] = None
    verified_by: str = "OFFLINE_OFFICER"

class UpdateActionStatusRequest(BaseModel):
    status: str  # PENDING, IN_PROGRESS, COMPLETED

# ==============================================================================
# 1. DECISIONS WITH TRACEABILITY & VERIFICATION
# ==============================================================================
@router.get("/meetings/{meeting_id}/decisions")
def get_meeting_decisions(meeting_id: str, db: Session = Depends(get_db)):
    """Retrieve all decisions with source speaker and audio timestamp citations"""
    decisions = db.query(Decision).filter(Decision.meeting_id == meeting_id).all()
    res = []
    for d in decisions:
        s_min = int((d.source_start_time or 0) // 60)
        s_sec = int((d.source_start_time or 0) % 60)
        e_min = int((d.source_end_time or 0) // 60)
        e_sec = int((d.source_end_time or 0) % 60)
        res.append({
            "id": d.id,
            "decision_text": d.decision_text,
            "final_text": d.final_text or d.decision_text,
            "source_speaker": d.source_speaker_label or "Speaker A",
            "source_start_time": d.source_start_time,
            "source_end_time": d.source_end_time,
            "source_timestamp_display": f"{s_min:02d}:{s_sec:02d} - {e_min:02d}:{e_sec:02d}",
            "ai_confidence": d.ai_confidence,
            "verification_status": d.verification_status,
            "verified_by": d.verified_by,
            "verified_at": d.verified_at.isoformat() if d.verified_at else None
        })
    return {"decisions": res, "total": len(res)}

@router.post("/decisions/{decision_id}/verify")
def verify_decision(decision_id: str, req: VerifyDecisionRequest, db: Session = Depends(get_db)):
    """Human verification endpoint: Accept, Edit, or Reject AI suggested decision"""
    d = db.query(Decision).filter(Decision.id == decision_id).first()
    if not d:
        raise HTTPException(status_code=404, detail="Decision not found.")

    action_upper = req.action.upper()
    if action_upper not in ("ACCEPT", "EDIT", "REJECT"):
        raise HTTPException(status_code=400, detail="Invalid verification action.")

    if action_upper == "ACCEPT":
        d.verification_status = "ACCEPTED"
        d.final_text = d.decision_text
        d.provenance_label = "HUMAN VERIFIED"
        evt = "AI_RESULT_ACCEPTED"
    elif action_upper == "EDIT":
        d.verification_status = "EDITED"
        d.final_text = req.final_text.strip() if req.final_text else d.decision_text
        d.provenance_label = "HUMAN VERIFIED"
        evt = "AI_RESULT_EDITED"
    elif action_upper == "REJECT":
        d.verification_status = "REJECTED"
        evt = "AI_RESULT_REJECTED"

    d.verified_by = req.verified_by
    d.verified_at = datetime.utcnow()
    db.commit()

    AuditService.log_event(
        db,
        event_type=evt,
        description=f"Decision {d.id[:8]} verified as {d.verification_status} by {req.verified_by}: '{d.final_text or d.decision_text}'",
        meeting_id=d.meeting_id,
        operator=req.verified_by
    )

    return {
        "status": "SUCCESS",
        "decision_id": d.id,
        "verification_status": d.verification_status,
        "provenance_label": d.provenance_label,
        "final_text": d.final_text
    }

# ==============================================================================
# 2. ACTION ITEMS WITH TRACEABILITY & VERIFICATION
# ==============================================================================
@router.get("/meetings/{meeting_id}/actions")
def get_meeting_actions(meeting_id: str, db: Session = Depends(get_db)):
    actions = db.query(ActionItem).filter(ActionItem.meeting_id == meeting_id).all()
    res = []
    for a in actions:
        s_min = int((a.source_start_time or 0) // 60)
        s_sec = int((a.source_start_time or 0) % 60)
        e_min = int((a.source_end_time or 0) // 60)
        e_sec = int((a.source_end_time or 0) % 60)
        res.append({
            "id": a.id,
            "task_description": a.task_description,
            "original_ai_text": a.original_ai_text or a.task_description,
            "final_text": a.final_text or a.task_description,
            "assigned_speaker": a.assigned_speaker_label or "Speaker A",
            "assigned_name": a.assigned_name or a.assigned_speaker_label or "Officer",
            "deadline_text": a.deadline_text or "Pending",
            "source_start_time": a.source_start_time,
            "source_end_time": a.source_end_time,
            "source_timestamp_display": f"{s_min:02d}:{s_sec:02d} - {e_min:02d}:{e_sec:02d}",
            "provenance_label": a.provenance_label or "AI-DERIVED",
            "verification_status": a.verification_status,
            "status": a.status,
            "verified_by": a.verified_by,
            "verified_at": a.verified_at.isoformat() if a.verified_at else None
        })
    return {"action_items": res, "total": len(res)}

@router.get("/meetings/{meeting_id}/deadlines")
def get_meeting_deadlines(meeting_id: str, db: Session = Depends(get_db)):
    """Dates, time limits and milestones stated in the meeting (not every action item has one)."""
    rows = db.query(Deadline).filter(Deadline.meeting_id == meeting_id).order_by(Deadline.created_at).all()
    return {
        "deadlines": [
            {
                "id": d.id,
                "deadline_text": d.deadline_date_str,
                "description": d.description,
                "responsible_party": d.responsible_party or "Not specified",
                "source_timestamps": d.source_timestamps,
                "provenance_label": d.provenance_label or "AI-DERIVED",
                "verification_status": d.verification_status
            }
            for d in rows
        ],
        "total": len(rows)
    }

@router.post("/actions/{action_id}/verify")
def verify_action_item(action_id: str, req: VerifyActionItemRequest, db: Session = Depends(get_db)):
    """Human verification for action items ([Accept], [Edit], [Reject])"""
    a = db.query(ActionItem).filter(ActionItem.id == action_id).first()
    if not a:
        raise HTTPException(status_code=404, detail="Action item not found.")

    action_upper = req.action.upper()
    if action_upper not in ("ACCEPT", "EDIT", "REJECT"):
        raise HTTPException(status_code=400, detail="Invalid verification action.")

    if action_upper == "ACCEPT":
        a.verification_status = "ACCEPTED"
        a.final_text = a.task_description
        a.provenance_label = "HUMAN VERIFIED"
        evt = "AI_RESULT_ACCEPTED"
    elif action_upper == "EDIT":
        a.verification_status = "EDITED"
        if req.updated_task:
            a.final_text = req.updated_task.strip()
        if req.updated_assignee:
            a.assigned_name = req.updated_assignee.strip()
        if req.updated_deadline:
            a.deadline_text = req.updated_deadline.strip()
        a.provenance_label = "HUMAN VERIFIED"
        evt = "AI_RESULT_EDITED"
    elif action_upper == "REJECT":
        a.verification_status = "REJECTED"
        evt = "AI_RESULT_REJECTED"

    a.verified_by = req.verified_by
    a.verified_at = datetime.utcnow()
    db.commit()

    AuditService.log_event(
        db,
        event_type=evt,
        description=f"Action item {a.id[:8]} verified as {a.verification_status} by {req.verified_by}: '{a.final_text or a.task_description}'",
        meeting_id=a.meeting_id,
        operator=req.verified_by
    )

    return {
        "status": "SUCCESS",
        "action_id": a.id,
        "verification_status": a.verification_status,
        "provenance_label": a.provenance_label,
        "task_description": a.final_text or a.task_description
    }

@router.put("/actions/{action_id}/status")
def update_action_status(action_id: str, req: UpdateActionStatusRequest, db: Session = Depends(get_db)):
    """Update execution lifecycle (PENDING, IN_PROGRESS, COMPLETED)"""
    a = db.query(ActionItem).filter(ActionItem.id == action_id).first()
    if not a:
        raise HTTPException(status_code=404, detail="Action item not found.")

    old_status = a.status
    a.status = req.status.upper()
    db.commit()

    AuditService.log_event(
        db,
        event_type="ACTION_STATUS_CHANGED",
        description=f"Action item status updated from {old_status} to {a.status} for task: '{a.task_description[:80]}'",
        meeting_id=a.meeting_id
    )

    return {"status": "SUCCESS", "action_id": a.id, "new_status": a.status}
