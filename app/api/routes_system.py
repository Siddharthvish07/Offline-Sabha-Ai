"""
Sabha AI - System Diagnostics, Model Management, Audit & Network Policy API
"""

from typing import Optional
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.database.schema import AuditLog, ModelRegistry, SystemEvent
from app.services.system_health import system_health_service
from app.services.model_manager import model_manager
from app.core.security import SecurityManager
from app.config import (
    MODEL_PROFILES, DEFAULT_MODEL_PROFILE, DEFAULT_LLM_MODEL,
    AUDIO_SAMPLE_RATE, OFFLINE_MODE_DEFAULT, ORGANIZATION_DEFAULT
)

router = APIRouter(prefix="/api/system", tags=["System Diagnostics & Governance"])

class CheckModelRequest(BaseModel):
    model_key: str

class UpdateSettingsRequest(BaseModel):
    default_model_profile: Optional[str] = "BALANCED"
    organization_name: Optional[str] = ORGANIZATION_DEFAULT
    selected_device_index: Optional[int] = None

@router.get("/health")
def get_system_health():
    """Execute complete 8-component diagnostics suite"""
    return system_health_service.run_full_diagnostics()

@router.get("/network")
def get_network_status():
    """Verify offline / network state"""
    return SecurityManager.check_network_status()

@router.get("/models")
def get_models_status():
    """Retrieve Model Management registry"""
    return {"models": model_manager.get_models_status()}

@router.post("/models/check")
def check_model(req: CheckModelRequest):
    """Run model verification test"""
    return model_manager.check_model(req.model_key)

@router.get("/audit")
def get_audit_logs(
    meeting_id: Optional[str] = None,
    event_type: Optional[str] = None,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """Fetch immutable government audit logs"""
    q = db.query(AuditLog).order_by(AuditLog.timestamp.desc())
    if meeting_id:
        q = q.filter(AuditLog.meeting_id == meeting_id)
    if event_type:
        q = q.filter(AuditLog.event_type == event_type)

    logs = q.limit(limit).all()
    res = []
    for l in logs:
        res.append({
            "id": l.id,
            "timestamp": l.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "event_type": l.event_type,
            "description": l.description,
            "operator": l.operator,
            "meeting_id": l.meeting_id,
            "ip_address": l.ip_address,
            "system_info": l.system_info
        })
    return {"audit_logs": res, "total": len(res)}

@router.get("/settings")
def get_system_settings():
    """Get active application settings and defaults"""
    from app.services.local_llm import local_llm_service
    return {
        "offline_mode_enforced": True,
        "default_model_profile": DEFAULT_MODEL_PROFILE,
        "available_profiles": MODEL_PROFILES,
        "llm_model": local_llm_service.model_name,
        "sample_rate": AUDIO_SAMPLE_RATE,
        "organization": ORGANIZATION_DEFAULT,
        "classification": "INTERNAL / OFFICIAL RECORD"
    }

class SelectQwenModelRequest(BaseModel):
    model_name: str

@router.get("/hardware")
def get_hardware_specs():
    """Detect CPU, System RAM, GPU, VRAM, and Disk space"""
    return model_manager.get_hardware_specs()

@router.get("/hardware-recommendations")
def get_hardware_and_recommendations():
    """Returns detected host hardware, Ollama status, and Qwen catalog with suitability recommendations"""
    hw = model_manager.get_hardware_specs()
    ollama_info = model_manager.detect_ollama_installation()
    catalog = model_manager.get_qwen_catalog()
    return {
        "hardware": hw,
        "ollama": ollama_info,
        "catalog": catalog,
        "selected_model": ollama_info["active_model"]
    }

@router.post("/models/select-qwen")
def select_qwen_model(req: SelectQwenModelRequest, db: Session = Depends(get_db)):
    """Set the active Qwen model ID and record audit log"""
    res = model_manager.set_configured_model(req.model_name)
    from app.core.audit import AuditService
    AuditService.log_event(
        db,
        event_type="MODEL_SELECTION_CHANGED",
        description=f"Active Qwen model set to '{req.model_name}' via Model Management.",
        metadata={"model_name": req.model_name}
    )
    return res

@router.get("/ollama/instructions")
def get_ollama_instructions():
    """Manual Windows installation instructions for Ollama and Qwen3"""
    return model_manager.get_installation_instructions()

# ==============================================================================
# SECURITY CONFIGURATION & MODEL IDENTITY
# ==============================================================================
@router.get("/security-config")
def get_security_config():
    """Security configuration section with clear status indicators"""
    return SecurityManager.get_security_configuration()

@router.get("/models/identity")
def get_current_model_identity():
    """Returns exact inspected model identity, distinguishing Qwen3 vs Qwen2.5"""
    from app.services.local_llm import local_llm_service
    return local_llm_service.get_model_identity()

# ==============================================================================
# BACKUP & RESTORE SUBSYSTEM
# ==============================================================================
from pathlib import Path
from app.core.backup import BackupService

class CreateBackupRequest(BaseModel):
    target_name: Optional[str] = None
    operator: str = "OFFLINE_OPERATOR"

class VerifyBackupRequest(BaseModel):
    backup_filename: str

class RestoreBackupRequest(BaseModel):
    backup_filename: str
    confirmation: bool = False
    operator: str = "OFFLINE_OPERATOR"

@router.get("/backups")
def list_system_backups():
    """List all available local backup archives"""
    return {"backups": BackupService.list_backups()}

@router.post("/backup/create")
def create_system_backup(req: CreateBackupRequest):
    """Create a verified institutional backup (.sabhabkp)"""
    try:
        res = BackupService.create_backup(target_name=req.target_name, operator=req.operator)
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/backup/verify")
def verify_system_backup(req: VerifyBackupRequest):
    """Verify backup integrity, manifest, and SQLite tables"""
    from app.config import BACKUP_DIR
    target = BACKUP_DIR / req.backup_filename
    res = BackupService.verify_backup(target)
    return res

@router.post("/backup/restore")
def restore_system_backup(req: RestoreBackupRequest):
    """Safely restore backup after verification and explicit confirmation"""
    from app.config import BACKUP_DIR
    target = BACKUP_DIR / req.backup_filename
    res = BackupService.restore_backup(
        backup_path=target,
        confirmation=req.confirmation,
        operator=req.operator
    )
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("error", "Restore failed"))
    return res

