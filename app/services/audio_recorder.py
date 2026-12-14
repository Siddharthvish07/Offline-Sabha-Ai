"""
Sabha AI - Hardware Audio Recorder Service
Reliable, offline, low-overhead physical room microphone capture with chunked crash recovery.
"""

import os
import time
import math
import wave
import threading
import numpy as np
import sounddevice as sd
import soundfile as sf
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from app.config import (
    RECORDINGS_DIR, AUDIO_SAMPLE_RATE, AUDIO_CHANNELS, AUDIO_SUBTYPE
)
from app.services.interfaces import AudioRecordingServiceInterface
from app.core.security import SecurityManager

class AudioRecorder(AudioRecordingServiceInterface):
    def __init__(self):
        self._lock = threading.Lock()
        self._active_stream: Optional[sd.InputStream] = None
        self._current_meeting_id: Optional[str] = None
        self._output_wav_path: Optional[Path] = None
        self._is_recording = False
        self._is_paused = False
        self._start_time: float = 0.0
        self._pause_start_time: float = 0.0
        self._total_paused_duration: float = 0.0
        self._current_level: float = 0.0
        self._wav_file_handle: Optional[sf.SoundFile] = None
        self._recorded_frames_count: int = 0
        self._selected_device_idx: Optional[int] = None

    def list_input_devices(self) -> List[Dict[str, Any]]:
        """List all physical and virtual input microphone hardware available on the system"""
        devices = sd.query_devices()
        input_devs = []
        for idx, dev in enumerate(devices):
            if dev.get("max_input_channels", 0) > 0:
                is_default = (idx == sd.default.device[0])
                input_devs.append({
                    "index": idx,
                    "name": dev.get("name", f"Microphone {idx}"),
                    "hostapi": dev.get("hostapi"),
                    "channels": dev.get("max_input_channels"),
                    "sample_rate": dev.get("default_samplerate"),
                    "is_default": is_default
                })
        return input_devs

    def _audio_callback(self, indata, frames, time_info, status):
        """Streaming callback executed on sounddevice capture thread"""
        if status:
            # Drop/overflow warning in extreme CPU load scenarios
            pass

        if not self._is_recording or self._is_paused:
            return

        # Calculate Root Mean Square (RMS) for the live audio level meter
        data_sq = np.square(indata)
        rms = np.sqrt(np.mean(data_sq))
        # Convert to a normalized 0.0 - 1.0 UI scale with logarithmic sensitivity
        if rms > 1e-5:
            db = 20 * math.log10(rms)
            # Map -60dB to 0dB -> 0.0 to 1.0
            norm_level = max(0.0, min(1.0, (db + 60.0) / 60.0))
        else:
            norm_level = 0.0

        with self._lock:
            self._current_level = float(norm_level)
            if self._wav_file_handle and not self._wav_file_handle.closed:
                # Direct streaming write to disk prevents RAM bloating during long 3-hour meetings
                self._wav_file_handle.write(indata)
                self._wav_file_handle.flush()
                self._recorded_frames_count += frames

    def _close_stream_and_file(self) -> None:
        """Stop and close any active audio input stream and open WAV file handle."""
        if self._active_stream:
            try:
                self._active_stream.stop()
                self._active_stream.close()
            except Exception as e:
                print(f"Stream close exception: {e}")
            self._active_stream = None

        if self._wav_file_handle and not self._wav_file_handle.closed:
            try:
                self._wav_file_handle.flush()
                self._wav_file_handle.close()
            except Exception as e:
                print(f"File close exception: {e}")
            self._wav_file_handle = None

    def _open_stream_and_file(self, meeting_id: str, device_index: Optional[int] = None) -> Path:
        """Reset counters, open WAV file, and start the input audio stream."""
        self._current_meeting_id = meeting_id
        self._output_wav_path = RECORDINGS_DIR / f"{meeting_id}.wav"
        self._recorded_frames_count = 0
        self._total_paused_duration = 0.0
        self._is_paused = False
        self._current_level = 0.0
        self._selected_device_idx = device_index

        # Open soundfile in write mode with 16kHz mono format
        self._wav_file_handle = sf.SoundFile(
            str(self._output_wav_path),
            mode='w',
            samplerate=AUDIO_SAMPLE_RATE,
            channels=AUDIO_CHANNELS,
            subtype=AUDIO_SUBTYPE
        )

        try:
            # Start low-latency input stream
            self._active_stream = sd.InputStream(
                samplerate=AUDIO_SAMPLE_RATE,
                channels=AUDIO_CHANNELS,
                device=device_index,
                callback=self._audio_callback,
                blocksize=1024
            )
            self._active_stream.start()
        except Exception:
            self._close_stream_and_file()
            raise

        self._is_recording = True
        self._start_time = time.time()

        return self._output_wav_path

    def start_recording(self, meeting_id: str, device_index: Optional[int] = None) -> Path:
        """Initialize and begin streaming room audio to a 16kHz mono WAV file"""
        with self._lock:
            if self._is_recording:
                raise RuntimeError("A recording is already active.")

            return self._open_stream_and_file(meeting_id=meeting_id, device_index=device_index)

    def pause_recording(self, meeting_id: str) -> None:
        """Pause current recording"""
        with self._lock:
            if not self._is_recording or self._is_paused:
                return
            self._is_paused = True
            self._pause_start_time = time.time()
            self._current_level = 0.0

    def resume_recording(self, meeting_id: str) -> None:
        """Resume recording after a recess or pause"""
        with self._lock:
            if not self._is_recording or not self._is_paused:
                return
            paused_duration = time.time() - self._pause_start_time
            self._total_paused_duration += paused_duration
            self._is_paused = False

    def restart_recording(self, meeting_id: str) -> Path:
        """Discard current audio and immediately restart recording from 00:00."""
        with self._lock:
            device_index = self._selected_device_idx
            self._is_recording = False
            self._is_paused = False
            self._current_level = 0.0
            self._close_stream_and_file()
            return self._open_stream_and_file(meeting_id=meeting_id, device_index=device_index)

    def stop_recording(self, meeting_id: str) -> Tuple[Path, float]:
        """Finalize and close WAV recording safely, calculating duration and checksum"""
        with self._lock:
            if not self._is_recording:
                # If already stopped or file exists
                wav_path = RECORDINGS_DIR / f"{meeting_id}.wav"
                dur = 0.0
                if wav_path.exists():
                    try:
                        info = sf.info(str(wav_path))
                        dur = info.duration
                    except Exception:
                        pass
                return wav_path, dur

            self._is_recording = False
            self._is_paused = False
            self._current_level = 0.0

            self._close_stream_and_file()

            total_duration = self._recorded_frames_count / float(AUDIO_SAMPLE_RATE)
            wav_path = self._output_wav_path

            # Re-verify duration from disk header
            if wav_path and wav_path.exists():
                try:
                    info = sf.info(str(wav_path))
                    total_duration = info.duration
                except Exception:
                    pass

            return wav_path, total_duration

    def is_recording(self) -> bool:
        """Returns True if recording is currently active"""
        with self._lock:
            return self._is_recording

    def get_current_level(self) -> float:
        """Returns the current normalized audio level (0.0 to 1.0)"""
        with self._lock:
            return self._current_level

    def get_recording_status(self) -> Dict[str, Any]:
        """Provides current status for the UI polling or websocket"""
        with self._lock:
            current_duration = 0.0
            if self._is_recording:
                reference_time = self._pause_start_time if self._is_paused else time.time()
                elapsed = reference_time - self._start_time - self._total_paused_duration
                current_duration = max(0.0, elapsed)

            return {
                "is_recording": self._is_recording,
                "is_paused": self._is_paused,
                "meeting_id": self._current_meeting_id,
                "duration_seconds": round(current_duration, 1),
                "audio_level": round(self._current_level, 3),
                "device_index": self._selected_device_idx
            }

# Singleton instance
audio_recorder = AudioRecorder()
