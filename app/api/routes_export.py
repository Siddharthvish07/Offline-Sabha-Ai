"""
Sabha AI - Export & Document Distribution API Endpoints
"""

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.database.schema import Export
from app.services.exporter import export_service

router = APIRouter(prefix="/api/export", tags=["Exports & Reporting"])

@router.get("/{meeting_id}/pdf")
def download_pdf(meeting_id: str):
    """Generate and return official Government PDF report"""
    try:
        pdf_path = export_service.export_pdf(meeting_id)
        return FileResponse(
            path=str(pdf_path),
            media_type="application/pdf",
            filename=pdf_path.name
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {e}")

@router.get("/{meeting_id}/docx")
def download_docx(meeting_id: str):
    """Generate and return editable Microsoft Word document"""
    try:
        docx_path = export_service.export_docx(meeting_id)
        return FileResponse(
            path=str(docx_path),
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            filename=docx_path.name
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DOCX generation failed: {e}")

@router.get("/{meeting_id}/json")
def download_json(meeting_id: str):
    """Export complete 6-layer structured JSON dataset"""
    try:
        json_path = export_service.export_json(meeting_id)
        return FileResponse(
            path=str(json_path),
            media_type="application/json",
            filename=json_path.name
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"JSON generation failed: {e}")

@router.get("/{meeting_id}/csv")
def download_csv(meeting_id: str):
    """Export timestamped speaker transcript as CSV"""
    try:
        csv_path = export_service.export_csv(meeting_id)
        return FileResponse(
            path=str(csv_path),
            media_type="text/csv",
            filename=csv_path.name
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CSV generation failed: {e}")

@router.get("/{meeting_id}/wav")
def download_wav(meeting_id: str):
    """Download original recorded physical meeting audio (lossless WAV)"""
    from app.config import RECORDINGS_DIR
    wav_path = RECORDINGS_DIR / f"{meeting_id}.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="Original WAV recording not found.")
    return FileResponse(
        path=str(wav_path),
        media_type="audio/wav",
        filename=f"SabhaAI_Recording_{meeting_id[:8]}.wav"
    )

@router.get("/{meeting_id}/history")
def get_export_history(meeting_id: str, db: Session = Depends(get_db)):
    """List historical exported files for this meeting"""
    exports = db.query(Export).filter(Export.meeting_id == meeting_id).order_by(Export.created_at.desc()).all()
    res = []
    for exp in exports:
        res.append({
            "id": exp.id,
            "export_type": exp.export_type,
            "file_size_kb": round((exp.file_size_bytes or 0) / 1024, 1),
            "created_at": exp.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "created_by": exp.created_by
        })
    return {"exports": res}
