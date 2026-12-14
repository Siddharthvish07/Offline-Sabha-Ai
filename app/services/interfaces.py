"""
Sabha AI - Service Interface Specifications
Allows future model replacement (e.g. Whisper -> NextGen STT, Pyannote -> Custom Diarizer, Qwen -> Llama)
without rewriting or refactoring the core desktop application.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

class AudioRecordingServiceInterface(ABC):
    @abstractmethod
    def start_recording(self, meeting_id: str, device_index: Optional[int] = None) -> Path:
        pass

    @abstractmethod
    def pause_recording(self, meeting_id: str) -> None:
        pass

    @abstractmethod
    def resume_recording(self, meeting_id: str) -> None:
        pass

    @abstractmethod
    def restart_recording(self, meeting_id: str) -> Path:
        pass

    @abstractmethod
    def stop_recording(self, meeting_id: str) -> Tuple[Path, float]:
        pass

    @abstractmethod
    def get_current_level(self) -> float:
        pass

    @abstractmethod
    def list_input_devices(self) -> List[Dict[str, Any]]:
        pass

class SpeechToTextServiceInterface(ABC):
    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        profile: str = "BALANCED",
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Returns:
        {
            "raw_text": str,
            "detected_language": str,
            "segments": [
                {"start": float, "end": float, "text": str, "confidence": float, "words": []}
            ]
        }
        """
        pass

class SpeakerDiarizationServiceInterface(ABC):
    @abstractmethod
    def diarize(
        self,
        audio_path: Path,
        known_transcript_segments: Optional[List[Dict[str, Any]]] = None,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Returns:
        [
            {"start": float, "end": float, "speaker_label": "Speaker A", "confidence": float}
        ]
        """
        pass

class TranscriptAlignmentServiceInterface(ABC):
    @abstractmethod
    def align(
        self,
        transcript_segments: List[Dict[str, Any]],
        diarization_segments: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Returns unified speaker-wise transcript turns:
        [
            {"speaker_label": "Speaker A", "start": float, "end": float, "text": str}
        ]
        """
        pass

class LocalLLMServiceInterface(ABC):
    @abstractmethod
    def generate_intelligence(
        self,
        meeting_title: str,
        speaker_turns: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Returns:
        {
            "summary": str,
            "key_points": List[str],
            "decisions": List[Dict[str, Any]],
            "action_items": List[Dict[str, Any]],
            "deadlines": List[Dict[str, Any]],
            "topics": List[Dict[str, Any]],
            "formal_mom": str
        }
        """
        pass

    @abstractmethod
    def answer_transcript_question(
        self,
        question: str,
        speaker_turns: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        pass

class SystemHealthServiceInterface(ABC):
    @abstractmethod
    def run_full_diagnostics(self) -> Dict[str, Any]:
        pass

class ModelManagementServiceInterface(ABC):
    @abstractmethod
    def get_models_status(self) -> List[Dict[str, Any]]:
        pass

class ExportServiceInterface(ABC):
    @abstractmethod
    def export_pdf(self, meeting_id: str) -> Path:
        pass

    @abstractmethod
    def export_docx(self, meeting_id: str) -> Path:
        pass

    @abstractmethod
    def export_json(self, meeting_id: str) -> Path:
        pass

    @abstractmethod
    def export_csv(self, meeting_id: str) -> Path:
        pass
