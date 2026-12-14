"""
Sabha AI - Cross-Meeting Full-Text Search Subsystem
Performs fast, localized text queries across transcripts, decisions, action items, and minutes.
"""

from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from sqlalchemy import or_
from app.database.connection import SessionLocal
from app.database.schema import (
    Meeting, SpeakerTranscript, Decision, ActionItem, MeetingMinutes
)

class SearchService:
    @staticmethod
    def search_all(query: str, department: Optional[str] = None) -> Dict[str, Any]:
        """Search across all meetings and structured layers"""
        db = SessionLocal()
        try:
            q_clean = query.strip()
            if not q_clean:
                return {"query": "", "transcripts": [], "decisions": [], "action_items": [], "meetings": []}

            # 1. Search Meetings
            m_query = db.query(Meeting).filter(
                or_(
                    Meeting.title.ilike(f"%{q_clean}%"),
                    Meeting.department.ilike(f"%{q_clean}%")
                )
            )
            if department:
                m_query = m_query.filter(Meeting.department == department)
            matched_meetings = [
                {
                    "id": m.id,
                    "title": m.title,
                    "department": m.department,
                    "date": m.scheduled_date.strftime("%d %b %Y") if m.scheduled_date else "",
                    "duration": m.duration_seconds
                } for m in m_query.limit(10).all()
            ]

            # 2. Search Transcripts
            t_query = db.query(SpeakerTranscript).filter(
                SpeakerTranscript.text.ilike(f"%{q_clean}%")
            )
            matched_transcripts = []
            for t in t_query.limit(20).all():
                s_min = int(t.start_time // 60)
                s_sec = int(t.start_time % 60)
                matched_transcripts.append({
                    "meeting_id": t.meeting_id,
                    "meeting_title": t.meeting.title if t.meeting else "Untitled",
                    "speaker": t.speaker.speaker_label if t.speaker else "Speaker",
                    "timestamp": f"{s_min:02d}:{s_sec:02d}",
                    "start_time": t.start_time,
                    "text": t.text
                })

            # 3. Search Decisions
            d_query = db.query(Decision).filter(
                or_(
                    Decision.decision_text.ilike(f"%{q_clean}%"),
                    Decision.final_text.ilike(f"%{q_clean}%")
                )
            )
            matched_decisions = [
                {
                    "meeting_id": d.meeting_id,
                    "meeting_title": d.meeting.title if d.meeting else "Untitled",
                    "text": d.final_text or d.decision_text,
                    "speaker": d.source_speaker_label or "Speaker A",
                    "status": d.verification_status
                } for d in d_query.limit(15).all()
            ]

            # 4. Search Action Items
            a_query = db.query(ActionItem).filter(
                ActionItem.task_description.ilike(f"%{q_clean}%")
            )
            matched_actions = [
                {
                    "meeting_id": a.meeting_id,
                    "meeting_title": a.meeting.title if a.meeting else "Untitled",
                    "task": a.task_description,
                    "assigned_to": a.assigned_name or a.assigned_speaker_label or "Officer",
                    "deadline": a.deadline_text,
                    "status": a.status
                } for a in a_query.limit(15).all()
            ]

            return {
                "query": q_clean,
                "meetings": matched_meetings,
                "transcripts": matched_transcripts,
                "decisions": matched_decisions,
                "action_items": matched_actions,
                "total_results": len(matched_meetings) + len(matched_transcripts) + len(matched_decisions) + len(matched_actions)
            }
        finally:
            db.close()

search_service = SearchService()
