"""
Sabha AI - Comprehensive Multi-Format Export Service
Generates official Government-Grade PDF reports (ReportLab), editable Word documents (python-docx),
structured JSON datasets, CSV transcripts, and plain-text minutes.
Ensures:
1. Clear demarcation between:
   - ORIGINAL TRANSCRIPT (Immutable Evidence)
   - AI-GENERATED CONTENT (Machine Intelligence)
   - HUMAN-VERIFIED CONTENT (Official Executive Minutes)
2. Complete model provenance (Provider, Model Family, Model Tag, Model Digest, Timestamp).
3. Cryptographic integrity metadata (SHA-256 audio hash).
4. Every generated export is logged in the database and audit trail.
"""

import html
import os
import csv
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from app.config import EXPORTS_DIR, LOCAL_LLM_MODEL
from app.database.connection import SessionLocal
from app.database.schema import (
    Meeting, Recording, Transcript, Speaker, SpeakerTranscript,
    Decision, ActionItem, Deadline, MeetingMinutes, Export, AuditLog
)
from app.services.interfaces import ExportServiceInterface
from app.core.audit import AuditService

class ExportService(ExportServiceInterface):
    def export_pdf(self, meeting_id: str) -> Path:
        """Generate official institutional PDF report using ReportLab"""
        db = SessionLocal()
        try:
            meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
            if not meeting:
                raise ValueError("Meeting not found.")

            recording = db.query(Recording).filter(Recording.meeting_id == meeting_id).first()
            decisions = db.query(Decision).filter(Decision.meeting_id == meeting_id).all()
            actions = db.query(ActionItem).filter(ActionItem.meeting_id == meeting_id).all()
            speakers = db.query(Speaker).filter(Speaker.meeting_id == meeting_id).all()
            minutes = db.query(MeetingMinutes).filter(MeetingMinutes.meeting_id == meeting_id).first()
            turns = db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).order_by(SpeakerTranscript.start_time).all()

            out_filename = f"SabhaAI_Report_{meeting_id[:8]}_{datetime.utcnow().strftime('%Y%m%d%H%M')}.pdf"
            pdf_path = EXPORTS_DIR / out_filename

            doc = SimpleDocTemplate(
                str(pdf_path),
                pagesize=A4,
                leftMargin=36,
                rightMargin=36,
                topMargin=36,
                bottomMargin=36
            )

            styles = getSampleStyleSheet()
            title_style = ParagraphStyle(
                "GovTitle",
                parent=styles["Heading1"],
                fontName="Helvetica-Bold",
                fontSize=16,
                leading=20,
                textColor=colors.HexColor("#0f2a4a"),
                alignment=1
            )
            subtitle_style = ParagraphStyle(
                "GovSubtitle",
                parent=styles["Normal"],
                fontName="Helvetica",
                fontSize=9,
                leading=12,
                textColor=colors.HexColor("#4a5568"),
                alignment=1
            )
            section_header_style = ParagraphStyle(
                "GovSectionHeader",
                parent=styles["Heading2"],
                fontName="Helvetica-Bold",
                fontSize=11,
                leading=15,
                textColor=colors.white,
                spaceBefore=10,
                spaceAfter=4
            )
            body_style = ParagraphStyle(
                "GovBody",
                parent=styles["Normal"],
                fontName="Helvetica",
                fontSize=9,
                leading=13,
                textColor=colors.HexColor("#1a202c")
            )
            table_header_style = ParagraphStyle(
                "GovTableHeader",
                parent=styles["Normal"],
                fontName="Helvetica-Bold",
                fontSize=8.5,
                leading=11,
                textColor=colors.white
            )

            elements = []

            # 1. Official Header
            elements.append(Paragraph("SABHA AI — OFFICIAL PROCEEDINGS & EVIDENCE REPORT", title_style))
            elements.append(Paragraph("OFFICE OF THE SECRETARY / INSTITUTIONAL DESK &bull; AIR-GAPPED OFFLINE PILOT &bull; SECURE RECORD", subtitle_style))
            elements.append(Spacer(1, 8))
            elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0f2a4a"), spaceAfter=10))

            # 2. Institutional Metadata & Provenance Table
            rec_hash = recording.sha256_hash if recording else "UNAVAILABLE"
            prov_text = f"{meeting.ai_provider or 'Ollama'} / {meeting.ai_model_family or 'Qwen3'} ({meeting.ai_model_tag or LOCAL_LLM_MODEL})"
            meta_data = [
                [
                    Paragraph("<b>Subject:</b>", body_style), Paragraph(meeting.title, body_style),
                    Paragraph("<b>Meeting ID:</b>", body_style), Paragraph(meeting.id[:12], body_style)
                ],
                [
                    Paragraph("<b>Department:</b>", body_style), Paragraph(meeting.department, body_style),
                    Paragraph("<b>Date / Time:</b>", body_style), Paragraph(meeting.scheduled_date.strftime("%d %b %Y, %H:%M UTC") if meeting.scheduled_date else "N/A", body_style)
                ],
                [
                    Paragraph("<b>Location:</b>", body_style), Paragraph(meeting.location, body_style),
                    Paragraph("<b>Duration:</b>", body_style), Paragraph(f"{int(meeting.duration_seconds // 60)} min {int(meeting.duration_seconds % 60)} sec", body_style)
                ],
                [
                    Paragraph("<b>Identified Speakers:</b>", body_style),
                    Paragraph(", ".join([s.display_name or s.speaker_label for s in speakers]) or "Speaker A", body_style),
                    Paragraph("<b>Classification:</b>", body_style), Paragraph("OFFICIAL RECORD", body_style)
                ],
                [
                    Paragraph("<b>Audio SHA-256:</b>", body_style),
                    Paragraph(f"<font size=7>{rec_hash[:48]}...</font>", body_style),
                    Paragraph("<b>AI Provenance:</b>", body_style),
                    Paragraph(f"<b>{prov_text}</b>", body_style)
                ]
            ]
            meta_table = Table(meta_data, colWidths=[95, 175, 80, 170])
            meta_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#f8fafc")),
                ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#cbd5e1")),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('PADDING', (0,0), (-1,-1), 3),
            ]))
            elements.append(meta_table)
            elements.append(Spacer(1, 10))

            # ==================================================================
            # SECTION I: ORIGINAL TRANSCRIPT (IMMUTABLE EVIDENCE)
            # ==================================================================
            sec1_banner = Table([[Paragraph("SECTION I: ORIGINAL TRANSCRIPT (IMMUTABLE EVIDENCE)", section_header_style)]], colWidths=[520])
            sec1_banner.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#1e3a8a")),
                ('PADDING', (0,0), (-1,-1), 4),
            ]))
            elements.append(sec1_banner)
            elements.append(Spacer(1, 6))

            # The built-in PDF font has no Devanagari glyphs: use the English transcript when ready
            pdf_use_english = bool(turns) and all(getattr(t, "text_en", None) for t in turns[:15])
            t_rows = [[
                Paragraph("#", table_header_style),
                Paragraph("Speaker", table_header_style),
                Paragraph("Timestamp", table_header_style),
                Paragraph(
                    "Transcript (English translation)" if pdf_use_english else "Original Spoken Words (Faster-Whisper)",
                    table_header_style
                )
            ]]
            for idx, t in enumerate(turns[:15], 1):  # Display prominent dialogue turns
                s_min = int(t.start_time // 60)
                s_sec = int(t.start_time % 60)
                e_min = int(t.end_time // 60)
                e_sec = int(t.end_time % 60)
                t_rows.append([
                    Paragraph(str(idx), body_style),
                    Paragraph(f"<b>{t.speaker.speaker_label if t.speaker else 'Speaker'}</b>", body_style),
                    Paragraph(f"{s_min:02d}:{s_sec:02d}-{e_min:02d}:{e_sec:02d}", body_style),
                    Paragraph(html.escape(t.text_en if pdf_use_english else (t.text or "")), body_style)
                ])

            t_table = Table(t_rows, colWidths=[20, 75, 75, 350])
            t_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#334155")),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
                ('PADDING', (0,0), (-1,-1), 3),
                ('VALIGN', (0,0), (-1,-1), 'TOP')
            ]))
            elements.append(t_table)
            if len(turns) > 15:
                elements.append(Paragraph(f"<i>... ({len(turns) - 15} additional turns preserved in complete transcript archive).</i>", body_style))
            elements.append(Spacer(1, 10))

            # ==================================================================
            # SECTION II: AI-GENERATED CONTENT (MACHINE INTELLIGENCE)
            # ==================================================================
            sec2_banner = Table([[Paragraph("SECTION II: AI-GENERATED CONTENT (MACHINE INTELLIGENCE)", section_header_style)]], colWidths=[520])
            sec2_banner.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#065f46")),
                ('PADDING', (0,0), (-1,-1), 4),
            ]))
            elements.append(sec2_banner)
            elements.append(Spacer(1, 6))

            # Executive Summary (AI Generated)
            summary_text = minutes.discussion_summary if minutes else "No summary available."
            elements.append(Paragraph(f"<b>AI Executive Synthesis ({prov_text}):</b>", body_style))
            elements.append(Paragraph(summary_text, body_style))
            elements.append(Spacer(1, 8))

            # AI Proposed Decisions & Action Items
            if decisions:
                dec_table_data = [[
                    Paragraph("#", table_header_style),
                    Paragraph("AI Proposed Decision", table_header_style),
                    Paragraph("Source Evidence", table_header_style),
                    Paragraph("Model Provenance", table_header_style)
                ]]
                for idx, d in enumerate(decisions, 1):
                    s_min = int((d.source_start_time or 0) // 60)
                    s_sec = int((d.source_start_time or 0) % 60)
                    dec_table_data.append([
                        Paragraph(str(idx), body_style),
                        Paragraph(d.original_ai_text or d.decision_text, body_style),
                        Paragraph(f"{d.source_speaker_label or 'Speaker'} ({s_min:02d}:{s_sec:02d})", body_style),
                        Paragraph(d.provenance_label or "AI-DERIVED", body_style)
                    ])
                dec_table = Table(dec_table_data, colWidths=[20, 240, 110, 150])
                dec_table.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#047857")),
                    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
                    ('PADDING', (0,0), (-1,-1), 3),
                    ('VALIGN', (0,0), (-1,-1), 'TOP')
                ]))
                elements.append(dec_table)
                elements.append(Spacer(1, 10))

            # ==================================================================
            # SECTION III: HUMAN-VERIFIED CONTENT (OFFICIAL EXECUTIVE RECORD)
            # ==================================================================
            sec3_banner = Table([[Paragraph("SECTION III: HUMAN-VERIFIED CONTENT (OFFICIAL EXECUTIVE RECORD)", section_header_style)]], colWidths=[520])
            sec3_banner.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#7c2d12")),
                ('PADDING', (0,0), (-1,-1), 4),
            ]))
            elements.append(sec3_banner)
            elements.append(Spacer(1, 6))

            if actions:
                act_table_data = [[
                    Paragraph("#", table_header_style),
                    Paragraph("Directive / Task", table_header_style),
                    Paragraph("Assigned Party", table_header_style),
                    Paragraph("Target Deadline", table_header_style),
                    Paragraph("Verification Status", table_header_style)
                ]]
                for idx, a in enumerate(actions, 1):
                    act_table_data.append([
                        Paragraph(str(idx), body_style),
                        Paragraph(a.final_text or a.task_description, body_style),
                        Paragraph(a.assigned_name or a.assigned_speaker_label or "Designated Officer", body_style),
                        Paragraph(a.deadline_text or "TBD", body_style),
                        Paragraph(f"<b>{a.verification_status}</b>", body_style)
                    ])
                act_table = Table(act_table_data, colWidths=[20, 220, 95, 85, 100])
                act_table.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#991b1b")),
                    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
                    ('PADDING', (0,0), (-1,-1), 3),
                    ('VALIGN', (0,0), (-1,-1), 'TOP')
                ]))
                elements.append(act_table)
            else:
                elements.append(Paragraph("No directives currently verified.", body_style))

            # Institutional Sign-off Block
            elements.append(Spacer(1, 20))
            sign_data = [
                [Paragraph("<b>Prepared by:</b>", body_style), Paragraph("<b>Verified by:</b>", body_style), Paragraph("<b>Approved by:</b>", body_style)],
                [Spacer(1, 18), Spacer(1, 18), Spacer(1, 18)],
                [Paragraph("____________________<br/>Recording Operator", body_style),
                 Paragraph("____________________<br/>Meeting Secretary", body_style),
                 Paragraph("____________________<br/>Chairperson / Lead Officer", body_style)]
            ]
            sign_table = Table(sign_data, colWidths=[170, 170, 170])
            sign_table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('PADDING', (0,0), (-1,-1), 2)
            ]))
            elements.append(sign_table)

            doc.build(elements)

            # Record in DB
            self._record_export(db, meeting_id, "PDF", pdf_path)
            AuditService.log_event(
                db,
                event_type="EXPORT_CREATED",
                description=f"Generated official PDF report: {out_filename} with full provenance & 3-section demarcation.",
                meeting_id=meeting_id
            )

            return pdf_path
        finally:
            db.close()

    def export_docx(self, meeting_id: str) -> Path:
        """Generate editable Microsoft Word (.docx) document with 3-section demarcation"""
        db = SessionLocal()
        try:
            meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
            if not meeting:
                raise ValueError("Meeting not found.")

            recording = db.query(Recording).filter(Recording.meeting_id == meeting_id).first()
            decisions = db.query(Decision).filter(Decision.meeting_id == meeting_id).all()
            actions = db.query(ActionItem).filter(ActionItem.meeting_id == meeting_id).all()
            speakers = db.query(Speaker).filter(Speaker.meeting_id == meeting_id).all()
            minutes = db.query(MeetingMinutes).filter(MeetingMinutes.meeting_id == meeting_id).first()
            turns = db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).order_by(SpeakerTranscript.start_time).all()

            out_filename = f"SabhaAI_Minutes_{meeting_id[:8]}_{datetime.utcnow().strftime('%Y%m%d%H%M')}.docx"
            docx_path = EXPORTS_DIR / out_filename

            doc = Document()

            # Heading
            h = doc.add_heading("MINUTES OF PROCEEDINGS & INSTITUTIONAL RECORD", level=0)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER

            p_sub = doc.add_paragraph("Sabha AI — Government-Grade Offline Meeting Intelligence")
            p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_sub.runs[0].font.size = Pt(10)
            p_sub.runs[0].font.color.rgb = RGBColor(100, 100, 100)

            doc.add_paragraph()

            # Metadata Table
            rec_hash = recording.sha256_hash if recording else "UNAVAILABLE"
            prov_text = f"{meeting.ai_provider or 'Ollama'} / {meeting.ai_model_family or 'Qwen3'} ({meeting.ai_model_tag or LOCAL_LLM_MODEL})"

            table = doc.add_table(rows=5, cols=2)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.rows[0].cells[0].text = f"Subject: {meeting.title}"
            table.rows[0].cells[1].text = f"Meeting ID: {meeting.id}"
            table.rows[1].cells[0].text = f"Department: {meeting.department}"
            table.rows[1].cells[1].text = f"Date: {meeting.scheduled_date.strftime('%d %B %Y, %H:%M UTC') if meeting.scheduled_date else 'N/A'}"
            table.rows[2].cells[0].text = f"Location: {meeting.location}"
            table.rows[2].cells[1].text = f"Duration: {int(meeting.duration_seconds // 60)} min {int(meeting.duration_seconds % 60)} sec"
            table.rows[3].cells[0].text = f"Identified Speakers: {', '.join([s.display_name or s.speaker_label for s in speakers])}"
            table.rows[3].cells[1].text = "Classification: OFFICIAL RECORD"
            table.rows[4].cells[0].text = f"Audio SHA-256: {rec_hash[:32]}..."
            table.rows[4].cells[1].text = f"AI Provenance: {prov_text}"

            doc.add_paragraph()

            # SECTION 1: ORIGINAL TRANSCRIPT
            doc.add_heading("SECTION 1: ORIGINAL TRANSCRIPT (IMMUTABLE EVIDENCE)", level=1)
            for t in turns:
                s_min = int(t.start_time // 60)
                s_sec = int(t.start_time % 60)
                p = doc.add_paragraph()
                r_spk = p.add_run(f"[{s_min:02d}:{s_sec:02d}] {t.speaker.speaker_label if t.speaker else 'Speaker'}: ")
                r_spk.bold = True
                p.add_run(t.text)

            # Hindi and English versions of the transcript (generated by the local model)
            for lang_title, lang_attr in (("HINDI TRANSCRIPT (हिंदी)", "text_hi"), ("ENGLISH TRANSCRIPT", "text_en")):
                if not any(getattr(t, lang_attr, None) for t in turns):
                    continue
                doc.add_heading(f"SECTION 1 ({'B' if lang_attr == 'text_hi' else 'C'}): {lang_title} - AI TRANSLATION", level=1)
                for t in turns:
                    s_min = int(t.start_time // 60)
                    s_sec = int(t.start_time % 60)
                    p = doc.add_paragraph()
                    r_spk = p.add_run(f"[{s_min:02d}:{s_sec:02d}] {t.speaker.speaker_label if t.speaker else 'Speaker'}: ")
                    r_spk.bold = True
                    p.add_run(getattr(t, lang_attr, None) or t.text)

            # SECTION 2: AI-GENERATED CONTENT
            doc.add_heading("SECTION 2: AI-GENERATED CONTENT (MACHINE INTELLIGENCE)", level=1)
            doc.add_paragraph(f"Synthesis Model: {prov_text}")
            doc.add_heading("AI Summary:", level=2)
            doc.add_paragraph(minutes.discussion_summary if minutes else "No summary recorded.")

            doc.add_heading("AI Proposed Decisions:", level=2)
            if decisions:
                d_table = doc.add_table(rows=1, cols=4)
                hdr = d_table.rows[0].cells
                hdr[0].text = "#"
                hdr[1].text = "Proposed Decision"
                hdr[2].text = "Source Speaker & Timestamp"
                hdr[3].text = "AI Provenance"
                for idx, d in enumerate(decisions, 1):
                    row = d_table.add_row().cells
                    row[0].text = str(idx)
                    row[1].text = d.original_ai_text or d.decision_text
                    st_str = f"{d.source_start_time:.1f}s" if d.source_start_time is not None else "N/A"
                    row[2].text = f"{d.source_speaker_label or 'Speaker'} ({st_str})"
                    row[3].text = d.provenance_label or "AI-DERIVED"
            else:
                doc.add_paragraph("No decisions proposed.")

            # SECTION 3: HUMAN-VERIFIED CONTENT
            doc.add_heading("SECTION 3: HUMAN-VERIFIED CONTENT (OFFICIAL EXECUTIVE MINUTES)", level=1)
            if actions:
                a_table = doc.add_table(rows=1, cols=4)
                hdr = a_table.rows[0].cells
                hdr[0].text = "#"
                hdr[1].text = "Verified Directive"
                hdr[2].text = "Assigned To"
                hdr[3].text = "Verification Status"
                for idx, a in enumerate(actions, 1):
                    row = a_table.add_row().cells
                    row[0].text = str(idx)
                    row[1].text = a.final_text or a.task_description
                    row[2].text = a.assigned_name or a.assigned_speaker_label or "Designated Officer"
                    row[3].text = a.verification_status
            else:
                doc.add_paragraph("No action items recorded.")

            doc.save(str(docx_path))

            self._record_export(db, meeting_id, "DOCX", docx_path)
            AuditService.log_event(
                db,
                event_type="EXPORT_CREATED",
                description=f"Generated Word document report: {out_filename} with 3-section demarcation.",
                meeting_id=meeting_id
            )

            return docx_path
        finally:
            db.close()

    def export_json(self, meeting_id: str) -> Path:
        """Export complete structured dataset with all 6 layers, provenance, and 3-section demarcation"""
        db = SessionLocal()
        try:
            meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
            if not meeting:
                raise ValueError("Meeting not found.")

            recording = db.query(Recording).filter(Recording.meeting_id == meeting_id).first()
            transcript = db.query(Transcript).filter(Transcript.meeting_id == meeting_id).first()
            speakers = db.query(Speaker).filter(Speaker.meeting_id == meeting_id).all()
            turns = db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).all()
            decisions = db.query(Decision).filter(Decision.meeting_id == meeting_id).all()
            actions = db.query(ActionItem).filter(ActionItem.meeting_id == meeting_id).all()
            deadlines = db.query(Deadline).filter(Deadline.meeting_id == meeting_id).all()
            minutes = db.query(MeetingMinutes).filter(MeetingMinutes.meeting_id == meeting_id).first()

            out_filename = f"SabhaAI_Data_{meeting_id[:8]}_{datetime.utcnow().strftime('%Y%m%d%H%M')}.json"
            json_path = EXPORTS_DIR / out_filename

            data = {
                "metadata": {
                    "application": "Sabha AI",
                    "version": "2.4.0-GOV",
                    "classification": "OFFICIAL RECORD",
                    "exported_at_utc": datetime.utcnow().isoformat()
                },
                "integrity_metadata": {
                    "audio_sha256": recording.sha256_hash if recording else None,
                    "audio_file_path": recording.file_path if recording else None,
                    "audio_file_size_bytes": recording.file_size_bytes if recording else 0,
                    "duration_seconds": meeting.duration_seconds
                },
                "model_provenance": {
                    "provider": meeting.ai_provider or "Ollama",
                    "model_family": meeting.ai_model_family or "Qwen3",
                    "model_tag": meeting.ai_model_tag or LOCAL_LLM_MODEL,
                    "model_digest": meeting.ai_model_digest,
                    "processing_timestamp": meeting.ai_processing_timestamp.isoformat() if meeting.ai_processing_timestamp else None
                },
                "meeting_details": {
                    "id": meeting.id,
                    "title": meeting.title,
                    "department": meeting.department,
                    "chair_person": meeting.chair_person,
                    "location": meeting.location,
                    "scheduled_date": meeting.scheduled_date.isoformat() if meeting.scheduled_date else None,
                    "status": meeting.status
                },
                "section_1_original_transcript": {
                    "raw_whisper_text": transcript.raw_text if transcript else "",
                    "detected_language": transcript.detected_language if transcript else "en",
                    "turns": [
                        {
                            "id": t.id,
                            "speaker": t.speaker.speaker_label if t.speaker else "Speaker A",
                            "start_time": t.start_time,
                            "end_time": t.end_time,
                            "text": t.text,
                            "text_hindi": getattr(t, "text_hi", None),
                            "text_english": getattr(t, "text_en", None)
                        } for t in turns
                    ]
                },
                "section_2_ai_generated_content": {
                    "summary": minutes.discussion_summary if minutes else "",
                    "proposed_decisions": [
                        {
                            "id": d.id,
                            "original_ai_text": d.original_ai_text or d.decision_text,
                            "source_speaker": d.source_speaker_label,
                            "source_start_time": d.source_start_time,
                            "source_end_time": d.source_end_time,
                            "provenance_label": d.provenance_label,
                            "provider": d.provider,
                            "model_family": d.model_family,
                            "model_tag": d.model_tag,
                            "model_digest": d.model_digest
                        } for d in decisions
                    ],
                    "proposed_action_items": [
                        {
                            "id": a.id,
                            "original_ai_task": a.original_ai_text or a.task_description,
                            "assigned_speaker": a.assigned_speaker_label,
                            "assigned_name": a.assigned_name,
                            "deadline": a.deadline_text,
                            "provenance_label": a.provenance_label,
                            "provider": a.provider,
                            "model_family": a.model_family,
                            "model_tag": a.model_tag,
                            "model_digest": a.model_digest
                        } for a in actions
                    ]
                },
                "section_3_human_verified_content": {
                    "formal_mom_markdown": minutes.formal_mom_markdown if minutes else "",
                    "verified_decisions": [
                        {
                            "id": d.id,
                            "final_text": d.final_text or d.decision_text,
                            "verification_status": d.verification_status,
                            "verified_by": d.verified_by,
                            "verified_at": d.verified_at.isoformat() if d.verified_at else None
                        } for d in decisions
                    ],
                    "verified_action_items": [
                        {
                            "id": a.id,
                            "final_task": a.final_text or a.task_description,
                            "verification_status": a.verification_status,
                            "execution_status": a.status,
                            "verified_by": a.verified_by,
                            "verified_at": a.verified_at.isoformat() if a.verified_at else None
                        } for a in actions
                    ]
                }
            }

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            self._record_export(db, meeting_id, "JSON", json_path)
            AuditService.log_event(
                db,
                event_type="EXPORT_CREATED",
                description=f"Exported JSON package with 3-section demarcation: {out_filename}.",
                meeting_id=meeting_id
            )

            return json_path
        finally:
            db.close()

    def export_csv(self, meeting_id: str) -> Path:
        """Export speaker-wise transcript as CSV with integrity & provenance metadata headers"""
        db = SessionLocal()
        try:
            meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
            recording = db.query(Recording).filter(Recording.meeting_id == meeting_id).first()
            turns = db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).order_by(SpeakerTranscript.start_time).all()

            out_filename = f"SabhaAI_Transcript_{meeting_id[:8]}_{datetime.utcnow().strftime('%Y%m%d%H%M')}.csv"
            csv_path = EXPORTS_DIR / out_filename

            rec_hash = recording.sha256_hash if recording else "UNAVAILABLE"
            prov_text = f"{meeting.ai_provider or 'Ollama'} / {meeting.ai_model_family or 'Qwen3'} ({meeting.ai_model_tag or LOCAL_LLM_MODEL})"

            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([f"# SABHA AI OFFICIAL PROCEEDINGS TRANSCRIPT EXPORT"])
                writer.writerow([f"# Meeting ID: {meeting.id if meeting else meeting_id}"])
                writer.writerow([f"# Subject: {meeting.title if meeting else 'Meeting'}"])
                writer.writerow([f"# Audio SHA-256: {rec_hash}"])
                writer.writerow([f"# AI Model Provenance: {prov_text}"])
                writer.writerow([f"# Section: ORIGINAL TRANSCRIPT (IMMUTABLE EVIDENCE)"])
                writer.writerow(["Turn", "Speaker", "Start_Time_Sec", "End_Time_Sec", "Timestamp_Display", "Spoken_Text", "Layer_Designation", "Hindi_Text", "English_Text"])
                for idx, t in enumerate(turns, 1):
                    s_min = int(t.start_time // 60)
                    s_sec = int(t.start_time % 60)
                    e_min = int(t.end_time // 60)
                    e_sec = int(t.end_time % 60)
                    ts_disp = f"{s_min:02d}:{s_sec:02d} - {e_min:02d}:{e_sec:02d}"
                    spk_label = t.speaker.speaker_label if t.speaker else "Speaker"
                    writer.writerow([idx, spk_label, t.start_time, t.end_time, ts_disp, t.text, f"Layer {t.layer} (Speech Evidence)", getattr(t, "text_hi", None) or "", getattr(t, "text_en", None) or ""])

            self._record_export(db, meeting_id, "CSV", csv_path)
            AuditService.log_event(
                db,
                event_type="EXPORT_CREATED",
                description=f"Exported CSV transcript with provenance header: {out_filename}.",
                meeting_id=meeting_id
            )

            return csv_path
        finally:
            db.close()

    def _record_export(self, db, meeting_id: str, export_type: str, file_path: Path):
        rec = Export(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            export_type=export_type,
            file_path=str(file_path),
            file_size_bytes=file_path.stat().st_size if file_path.exists() else 0,
            created_by="OFFLINE_OPERATOR"
        )
        db.add(rec)
        db.commit()

# Singleton instance
export_service = ExportService()
