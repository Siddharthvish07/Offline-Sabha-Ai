"""
Sabha AI - Search API Route
"""

from typing import Optional
from fastapi import APIRouter, Query
from app.services.search_service import search_service

router = APIRouter(prefix="/api/search", tags=["Full-Text Search"])

@router.get("")
def search(q: str = Query("", description="Search term across all transcripts, decisions, and minutes"), department: Optional[str] = None):
    return search_service.search_all(query=q, department=department)
