"""
Sabha AI - Immutable Audit Logging Subsystem
Ensures complete institutional accountability and chain-of-custody tracking.
"""

import json
from datetime import datetime
from typing import Optional, Dict, Any
from sqlalchemy.orm import Session
from app.database.schema import AuditLog, SystemEvent

class AuditService:
    @staticmethod
    def log_event(
        db: Session,
        event_type: str,
        description: str,
        operator: str = "OFFLINE_OFFICER",
        meeting_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        ip_address: str = "127.0.0.1"
    ) -> AuditLog:
        """Create an append-only audit trail record"""
        entry = AuditLog(
            timestamp=datetime.utcnow(),
            event_type=event_type,
            description=description,
            operator=operator,
            meeting_id=meeting_id,
            ip_address=ip_address,
            system_info="Sabha AI Secure Institutional Desktop",
            metadata_json=json.dumps(metadata) if metadata else None
        )
        db.add(entry)
        db.commit()
        db.refresh(entry)
        return entry

    @staticmethod
    def log_system_event(
        db: Session,
        level: str,
        subsystem: str,
        message: str,
        details: Optional[Dict[str, Any]] = None
    ) -> SystemEvent:
        """Log technical system runtime diagnostics"""
        event = SystemEvent(
            event_time=datetime.utcnow(),
            level=level.upper(),
            subsystem=subsystem,
            message=message,
            details_json=json.dumps(details) if details else None
        )
        db.add(event)
        db.commit()
        db.refresh(event)
        return event
