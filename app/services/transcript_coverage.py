"""
Sabha AI - Transcript Coverage & Timeline Audit Gate
Validates that Faster-Whisper transcribed the COMPLETE physical WAV audio
from start to finish without silent truncation, dropped segments, or early stopping.

Contract:
- Inspects physical audio acoustic energy (RMS) to determine genuine speech vs silence.
- Calculates last detected speech timestamp vs last transcript timestamp.
- Detects unexplained missing speech gaps (> 5s of acoustic energy without transcript).
- Blocks meeting completion if transcript coverage is partial.
"""

import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional


class TranscriptCoverageGate:
    """
    Authoritative gate validating that transcribed dialogue spans the physical audio recording.
    """

    @staticmethod
    def inspect_audio_timeline(audio_path: Path) -> Dict[str, Any]:
        """
        Scan physical WAV audio using acoustic energy (RMS) in 0.5s windows.
        Distinguishes:
        - genuine silence (rms < 0.003)
        - microphone noise (0.003 <= rms < 0.008)
        - acoustic speech (rms >= 0.008)
        """
        data, sr = sf.read(str(audio_path), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)

        total_duration = len(data) / float(sr)
        if total_duration <= 0.0:
            return {
                "audio_duration": 0.0,
                "first_detected_speech": 0.0,
                "last_detected_speech": 0.0,
                "detected_speech_duration": 0.0,
                "speech_intervals": []
            }

        window_sec = 0.5
        hop_sec = 0.25
        window_samples = int(window_sec * sr)
        hop_samples = int(hop_sec * sr)

        speech_intervals: List[Tuple[float, float]] = []
        in_speech = False
        speech_start = 0.0
        last_speech_time = 0.0
        first_speech_time: Optional[float] = None
        total_speech_sec = 0.0

        for offset in range(0, len(data) - window_samples + 1, hop_samples):
            chunk = data[offset : offset + window_samples]
            rms = float(np.sqrt(np.mean(np.square(chunk))))
            t_curr = offset / float(sr)

            # Speech threshold: clear acoustic energy
            is_speech = rms >= 0.007

            if is_speech:
                if first_speech_time is None:
                    first_speech_time = round(t_curr, 2)
                last_speech_time = round(t_curr + window_sec, 2)
                total_speech_sec += hop_sec

                if not in_speech:
                    in_speech = True
                    speech_start = round(t_curr, 2)
            else:
                if in_speech:
                    in_speech = False
                    speech_end = round(t_curr + window_sec, 2)
                    if speech_end - speech_start >= 0.4:
                        speech_intervals.append((speech_start, speech_end))

        if in_speech:
            speech_intervals.append((speech_start, round(total_duration, 2)))

        first_speech = first_speech_time if first_speech_time is not None else 0.0
        last_speech = min(total_duration, last_speech_time)

        return {
            "audio_duration": round(total_duration, 2),
            "first_detected_speech": round(first_speech, 2),
            "last_detected_speech": round(last_speech, 2),
            "detected_speech_duration": round(total_speech_sec, 2),
            "speech_intervals": speech_intervals
        }

    @classmethod
    def evaluate_coverage(
        cls,
        audio_path: Path,
        segments: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Evaluate transcript coverage against physical acoustic speech.

        Returns comprehensive audit dictionary with:
        - passed: bool
        - audio_duration: float
        - last_detected_speech: float
        - first_transcript_start: float
        - last_transcript_end: float
        - transcript_coverage_pct: float
        - segment_count: int
        - missing_speech_gaps: list
        - status: "PASS" | "PARTIAL_COVERAGE"
        - failure_reason: Optional[str]
        """
        timeline = cls.inspect_audio_timeline(audio_path)
        audio_dur = timeline["audio_duration"]
        last_speech = timeline["last_detected_speech"]
        first_speech = timeline["first_detected_speech"]
        detected_speech_dur = timeline["detected_speech_duration"]

        if not segments:
            # If audio had detected speech > 3s, failing is mandatory
            if last_speech > 3.0 and detected_speech_dur > 2.0:
                return {
                    "passed": False,
                    "status": "PARTIAL_COVERAGE",
                    "failure_reason": f"Zero transcript segments produced but audio has {detected_speech_dur:.1f}s of detected speech (up to {last_speech:.1f}s).",
                    "audio_duration": audio_dur,
                    "last_detected_speech": last_speech,
                    "first_detected_speech": first_speech,
                    "detected_speech_duration": detected_speech_dur,
                    "first_transcript_start": 0.0,
                    "last_transcript_end": 0.0,
                    "transcript_coverage_pct": 0.0,
                    "segment_count": 0,
                    "missing_speech_gaps": [(first_speech, last_speech)]
                }
            else:
                return {
                    "passed": True,
                    "status": "PASS",
                    "failure_reason": None,
                    "audio_duration": audio_dur,
                    "last_detected_speech": last_speech,
                    "first_detected_speech": first_speech,
                    "detected_speech_duration": detected_speech_dur,
                    "first_transcript_start": 0.0,
                    "last_transcript_end": 0.0,
                    "transcript_coverage_pct": 100.0,
                    "segment_count": 0,
                    "missing_speech_gaps": []
                }

        starts = [float(s.get("start") if "start" in s else s.get("start_time", 0.0)) for s in segments]
        ends = [float(s.get("end") if "end" in s else s.get("end_time", 0.0)) for s in segments]

        first_t = round(min(starts), 2)
        last_t = round(max(ends), 2)

        # Baseline reference for coverage: speech endpoint or audio duration
        speech_ref = last_speech if last_speech > 5.0 else audio_dur
        coverage_pct = round(min(100.0, (last_t / max(1.0, speech_ref)) * 100.0), 1)

        # Detect unexplained speech gaps: continuous speech interval (> 5s) with NO transcript overlap
        missing_gaps: List[Dict[str, Any]] = []
        for s_start, s_end in timeline["speech_intervals"]:
            dur = s_end - s_start
            if dur >= 4.0:
                # Check overlap with any transcript segment
                has_overlap = any(
                    max(0.0, min(s_end, e) - max(s_start, s)) >= 1.0
                    for s, e in zip(starts, ends)
                )
                if not has_overlap:
                    missing_gaps.append({
                        "gap_start": s_start,
                        "gap_end": s_end,
                        "gap_duration": round(dur, 2),
                        "type": "UNTRANSCRIBED_SPEECH"
                    })

        # Coverage Gate Rules:
        # 1. Truncation check: speech continues > 12s past the transcript end
        is_truncated = (last_speech > 15.0) and (last_t < (last_speech - 12.0))
        # 2. Large missing speech gaps check
        has_major_gaps = any(g["gap_duration"] >= 10.0 for g in missing_gaps)

        if is_truncated:
            passed = False
            status = "PARTIAL_COVERAGE"
            failure_reason = (
                f"Transcript stopped prematurely at {last_t:.1f}s while physical speech "
                f"continues until {last_speech:.1f}s (audio duration: {audio_dur:.1f}s, coverage: {coverage_pct}%). "
                f"Missing {round(last_speech - last_t, 1)}s of spoken dialogue."
            )
        elif has_major_gaps:
            passed = False
            status = "PARTIAL_COVERAGE"
            gap_strs = [f"{g['gap_start']}s-{g['gap_end']}s ({g['gap_duration']}s)" for g in missing_gaps]
            failure_reason = f"Transcript has unexplained missing speech gap(s): {gap_strs}."
        else:
            passed = True
            status = "PASS"
            failure_reason = None

        return {
            "passed": passed,
            "status": status,
            "failure_reason": failure_reason,
            "audio_duration": audio_dur,
            "last_detected_speech": last_speech,
            "first_detected_speech": first_speech,
            "detected_speech_duration": detected_speech_dur,
            "first_transcript_start": first_t,
            "last_transcript_end": last_t,
            "transcript_coverage_pct": coverage_pct,
            "segment_count": len(segments),
            "missing_speech_gaps": missing_gaps
        }
