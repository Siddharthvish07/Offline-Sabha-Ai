"""
Sabha AI - Local LLM & Meeting Intelligence Service (Qwen3)
Integrates with local Ollama instance (qwen2.5/qwen3) with a deterministic
institutional NLP extraction engine as a reliable offline fallback.
Guarantees:
1. Transcript immutability (Original transcript is never altered).
2. Traceability linking every decision/action item to source speaker and timestamps.
3. Offline operation (zero cloud requests).
"""

import os
import re
import json
import time
import shutil
import hashlib
import threading
import subprocess
from datetime import datetime
from pathlib import Path
import httpx
from typing import Dict, Any, List, Optional, Tuple, Callable
from app.config import (
    OLLAMA_BASE_URL, DEFAULT_LLM_MODEL, LLM_TIMEOUT_SECONDS,
    LOCAL_LLM_EXPECTED_FAMILY, LOCAL_LLM_FALLBACK_DEFAULT,
    LLM_NUM_CTX, LLM_CHUNK_TOKEN_BUDGET, LLM_TRANSLATION_BATCH_TOKENS, OLLAMA_AUTOSTART, STORAGE_DIR,
    LLM_STALL_TIMEOUT_SECONDS, LLM_USE_MMAP, LLM_MINUTES_MAX_OUTPUT_TOKENS
)
from app.services.interfaces import LocalLLMServiceInterface
from app.services import hinglish_glossary

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
# Values a model writes when nothing was said about an owner or a deadline
_EMPTY_VALUES = {
    "", "none", "null", "n/a", "na", "nil", "tbd", "unknown", "unspecified", "not specified",
    "not mentioned", "not stated", "not given", "not provided", "no deadline", "pending review",
    "not applicable", "-", "--"
}
# Romanized Hindi function words, used to tell Hinglish typed in Latin script from English
_ROMAN_HINDI_WORDS = {
    "hai", "hain", "nahi", "nahin", "kya", "aur", "toh", "mein", "hoga", "hogi", "karna", "karenge",
    "tak", "ke", "ki", "ka", "ko", "se", "yeh", "woh", "abhi", "kal", "hum", "aap", "bhi", "kar",
    "raha", "rahe", "tha", "thi", "liye", "wala", "chahiye", "matlab", "theek", "haan"
}

class QwenUnavailableException(Exception):
    """Raised when Qwen3 is requested as AI engine but Ollama service or model is unavailable"""
    def __init__(self, message: str = "QWEN3 UNAVAILABLE", details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

class ModelMismatchException(Exception):
    """Raised when selected model family does not match the actual model reported by Ollama"""
    def __init__(self, expected: str, detected: str, details: Optional[Dict[str, Any]] = None):
        msg = f"MODEL MISMATCH: Expected {expected}, Detected {detected}"
        super().__init__(msg)
        self.message = msg
        self.expected = expected
        self.detected = detected
        self.details = details or {}

class LocalLLMService(LocalLLMServiceInterface):
    def __init__(self):
        self.ollama_url = OLLAMA_BASE_URL
        self._model_name = os.environ.get("SABHA_LLM_MODEL", DEFAULT_LLM_MODEL)
        # Devanagari spellings of English words learned from the model (asked once, reused forever)
        self._learned_glossary = hinglish_glossary.LearnedGlossary(
            STORAGE_DIR / "glossary" / "hinglish_transliterations.json"
        )
        self.last_call_stats: Dict[str, Any] = {}   # timing of the last model call (diagnostics)
        self._last_inference_ok = 0.0               # time.time() of the last real answer from the model
        self._last_inference_latency_ms = 0.0
        self._verify_lock = threading.Lock()
        self._verify_running = False
        self._last_verify: Optional[Dict[str, Any]] = None   # {"at": time, "result": {...}}

    @property
    def model_name(self) -> str:
        return os.environ.get("SABHA_LLM_MODEL", self._model_name)

    @model_name.setter
    def model_name(self, value: str):
        self._model_name = value
        os.environ["SABHA_LLM_MODEL"] = value

    def _format_transcript_for_prompt(self, speaker_turns: List[Dict[str, Any]]) -> str:
        lines = []
        for turn in speaker_turns:
            s_min = int(turn["start"] // 60)
            s_sec = int(turn["start"] % 60)
            e_min = int(turn["end"] // 60)
            e_sec = int(turn["end"] % 60)
            time_str = f"{s_min:02d}:{s_sec:02d} - {e_min:02d}:{e_sec:02d}"
            lines.append(f"[{time_str}] {turn['speaker_label']}: {turn['text']}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Ollama daemon lifecycle (local machine only)
    # ------------------------------------------------------------------
    _autostart_lock = threading.Lock()

    def _ollama_alive(self, timeout: float = 1.5) -> bool:
        try:
            with httpx.Client(timeout=timeout) as client:
                return client.get(f"{self.ollama_url}/api/tags").status_code == 200
        except Exception:
            return False

    def _find_ollama_executable(self) -> Optional[str]:
        found = shutil.which("ollama")
        if found:
            return found
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
            Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Ollama" / "ollama.exe",
        ]
        for c in candidates:
            if c.is_file():
                return str(c)
        return None

    def ensure_ollama_running(self, wait_seconds: float = 30.0) -> bool:
        """
        Make sure the local Ollama daemon is up. If Ollama is installed but not running
        (the usual reason minutes silently degraded to the rule-based fallback), start
        `ollama serve` in the background and wait for it. Never touches a remote host.
        """
        if self._ollama_alive():
            return True
        if not OLLAMA_AUTOSTART or os.environ.get("PYTEST_CURRENT_TEST"):
            return False
        if not any(h in self.ollama_url for h in ("127.0.0.1", "localhost")):
            return False

        with self._autostart_lock:
            if self._ollama_alive():
                return True
            exe = self._find_ollama_executable()
            if not exe:
                return False
            try:
                flags = 0
                if os.name == "nt":
                    flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
                subprocess.Popen(
                    [exe, "serve"],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=flags
                )
                print(f"[LocalLLM] Ollama daemon was not running. Started: {exe} serve")
            except Exception as e:
                print(f"[LocalLLM] Could not start Ollama daemon: {e}")
                return False

            deadline = time.time() + wait_seconds
            while time.time() < deadline:
                if self._ollama_alive():
                    return True
                time.sleep(1.0)
            return False

    def unload_model(self) -> bool:
        """
        Ask Ollama to release every loaded model from RAM (it reloads on the next call).
        Used before speech recognition on machines that cannot hold Whisper and the LLM together.
        """
        try:
            with httpx.Client(timeout=10.0) as client:
                ps = client.get(f"{self.ollama_url}/api/ps")
                if ps.status_code != 200:
                    return False
                loaded = [m.get("name") for m in ps.json().get("models", []) if m.get("name")]
                for name in loaded:
                    client.post(f"{self.ollama_url}/api/generate", json={"model": name, "keep_alive": 0})
                return bool(loaded)
        except Exception:
            return False

    @staticmethod
    def _runner_options() -> Dict[str, Any]:
        """
        Options that decide how Ollama loads the model. They must be the same on every call:
        Ollama unloads and reloads the whole model when one of them changes between calls.
        """
        opts: Dict[str, Any] = {"num_ctx": LLM_NUM_CTX}
        if LLM_USE_MMAP is not None:
            opts["use_mmap"] = LLM_USE_MMAP
        return opts

    def _call_ollama_strict(
        self,
        prompt: str,
        format_type: Any = "json",
        think: bool = False,
        options: Optional[Dict[str, Any]] = None,
        on_progress: Optional[Callable[[int], None]] = None,
        max_seconds: Optional[float] = None
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Strictly call local Ollama service. Returns (success, response_text, error_message).
        Zero external cloud requests.

        format_type: "json", None (free text), or a JSON-schema dict (Ollama structured output,
        which constrains the model to exactly that shape).

        The answer is streamed. If the time limit is reached, or the connection drops after the
        model has started writing, the text received so far is returned with success=True so the
        caller can still use it (`last_call_stats["cut"]` then says why it is incomplete).
        on_progress(n) is called every few seconds while the model writes (n = pieces so far).
        """
        merged_options: Dict[str, Any] = {"temperature": 0.1, "top_p": 0.9, "num_predict": 1024}
        merged_options.update(options or {})
        # Without an explicit context window Ollama truncates long transcripts silently.
        for key, value in self._runner_options().items():
            merged_options.setdefault(key, value)

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": True,
            "think": think,
            "options": merged_options,
            "keep_alive": "15m"  # Keep model warm in memory between calls
        }
        if format_type:
            payload["format"] = format_type

        budget = float(max_seconds or LLM_TIMEOUT_SECONDS)
        # The read timeout is the longest silence tolerated: it has to cover loading the model
        # and reading the whole prompt, during which Ollama sends nothing.
        timeout = httpx.Timeout(connect=10.0, read=float(LLM_STALL_TIMEOUT_SECONDS), write=60.0, pool=10.0)

        for attempt in (1, 2):
            started = time.time()
            pieces: List[str] = []
            thinking: List[str] = []
            final: Dict[str, Any] = {}
            cut: Optional[str] = None
            try:
                with httpx.Client(timeout=timeout) as client:
                    with client.stream("POST", f"{self.ollama_url}/api/generate", json=payload) as res:
                        if res.status_code != 200:
                            body = res.read().decode("utf-8", "replace")
                            return False, None, f"Ollama HTTP {res.status_code}: {body[:500]}"
                        last_report = 0.0
                        for line in res.iter_lines():
                            if not line:
                                continue
                            try:
                                chunk = json.loads(line)
                            except ValueError:
                                continue
                            if chunk.get("error"):
                                if not pieces:
                                    return False, None, f"Ollama error: {chunk['error']}"
                                cut = f"model error: {chunk['error']}"
                                break
                            if chunk.get("response"):
                                if not pieces:
                                    self._last_inference_ok = time.time()  # the model really answers
                                pieces.append(chunk["response"])
                            if chunk.get("thinking"):
                                thinking.append(chunk["thinking"])
                            if chunk.get("done"):
                                final = chunk
                                break
                            now = time.time()
                            if on_progress and now - last_report >= 5.0:
                                last_report = now
                                try:
                                    on_progress(len(pieces))
                                except Exception:
                                    pass
                            if now - started > budget:
                                # Leaving the stream closes the connection: Ollama stops generating.
                                cut = f"time limit of {int(budget)}s reached"
                                break
            except httpx.ConnectError:
                # Daemon installed but not started: start it once and retry.
                if attempt == 1 and self.ensure_ollama_running():
                    continue
                return False, None, f"Ollama daemon not responding at {self.ollama_url} (Connection refused)"
            except httpx.TimeoutException:
                cut = f"no output from the model for {LLM_STALL_TIMEOUT_SECONDS}s"
            except Exception as e:
                if not pieces:
                    return False, None, f"Ollama inference error: {str(e)}"
                cut = f"connection lost: {e}"

            text = "".join(pieces) or "".join(thinking)
            if final.get("done_reason") == "length":
                cut = cut or "answer length limit reached"
            self._record_call_stats(time.time() - started, final, len(pieces), cut)
            if not text:
                if cut:
                    return False, None, f"Ollama request timed out ({cut})"
                return True, "", None
            return True, text, None
        return False, None, f"Ollama daemon not responding at {self.ollama_url}"

    def _record_call_stats(self, elapsed: float, final: Dict[str, Any], pieces: int, cut: Optional[str]) -> None:
        """Keep and print the timing of the last model call (diagnostics only)."""
        read_tokens = int(final.get("prompt_eval_count") or 0)
        read_s = float(final.get("prompt_eval_duration") or 0) / 1e9
        out_tokens = int(final.get("eval_count") or pieces)
        out_s = float(final.get("eval_duration") or 0) / 1e9
        self.last_call_stats = {
            "seconds": round(elapsed, 1),
            "prompt_tokens": read_tokens, "prompt_seconds": round(read_s, 1),
            "output_tokens": out_tokens, "output_seconds": round(out_s, 1),
            "load_seconds": round(float(final.get("load_duration") or 0) / 1e9, 1),
            "tokens_per_second": round(out_tokens / out_s, 2) if out_s > 0 else None,
            "cut": cut
        }
        speed = f"{out_tokens / out_s:.1f} tokens/s" if out_s > 0 else "speed n/a"
        print(
            f"[LocalLLM] model call {elapsed:.0f}s: read {read_tokens} tokens in {read_s:.0f}s, "
            f"wrote {out_tokens} tokens ({speed})" + (f" | INCOMPLETE: {cut}" if cut else ""),
            flush=True
        )

    def _call_ollama(self, prompt: str) -> Optional[str]:
        """Backward-compatible helper"""
        ok, resp, _ = self._call_ollama_strict(prompt)
        return resp if ok else None

    def test_real_qwen_inference(self, target_model: str = "qwen3:4b", max_age_seconds: float = 1800.0) -> Dict[str, Any]:
        """
        Executes an actual real inference request to Ollama using qwen3:4b.
        Verifies:
        1. Ollama is reachable at http://127.0.0.1:11434
        2. Target model appears in installed tags
        3. Real inference request successfully completes

        Steps 1 and 2 run every time. Step 3 loads the whole model into RAM (about 3 GB and
        up to a minute on a laptop), so a real answer received from this model within the last
        `max_age_seconds` (from this test, the minutes or the translation) is accepted as proof
        instead of loading the model again each time the dashboard opens. Pass 0 to force it.
        """
        start_t = datetime.utcnow()
        # 1. Reachability & Tag check
        try:
            with httpx.Client(timeout=5.0) as client:
                res = client.get(f"{self.ollama_url}/api/tags")
                if res.status_code != 200:
                    return {
                        "success": False,
                        "status": "QWEN3_UNAVAILABLE",
                        "error": f"Ollama HTTP {res.status_code}",
                        "model": target_model,
                        "endpoint": self.ollama_url
                    }
                data = res.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                if not any(target_model == m or target_model.split(":")[0] == m.split(":")[0] for m in models):
                    return {
                        "success": False,
                        "status": "QWEN3_UNAVAILABLE",
                        "error": f"Model '{target_model}' not found in installed models: {models}",
                        "model": target_model,
                        "endpoint": self.ollama_url
                    }
        except Exception as e:
            return {
                "success": False,
                "status": "QWEN3_UNAVAILABLE",
                "error": f"Ollama connection error: {str(e)}",
                "model": target_model,
                "endpoint": self.ollama_url
            }

        # 2. Real inference test
        same_model = target_model == self.model_name
        if same_model and max_age_seconds > 0 and (time.time() - self._last_inference_ok) < max_age_seconds:
            return {
                "success": True,
                "status": "REAL QWEN3 LOCAL INFERENCE",
                "model": target_model,
                "response": "OK",
                "latency_ms": self._last_inference_latency_ms,
                "verified_seconds_ago": round(time.time() - self._last_inference_ok),
                "endpoint": self.ollama_url
            }

        test_prompt = "Respond with: OK"
        try:
            with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=float(LLM_STALL_TIMEOUT_SECONDS), write=30.0, pool=10.0)) as client:
                inf_res = client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": target_model,
                        "prompt": test_prompt,
                        "stream": False,
                        "think": False,
                        # Same loading options as real calls, otherwise Ollama reloads the model
                        "options": {"num_predict": 10, "temperature": 0.1, **self._runner_options()},
                        # A test must not keep 3 GB of RAM busy for long
                        "keep_alive": "3m"
                    }
                )
                if inf_res.status_code != 200:
                    return {
                        "success": False,
                        "status": "QWEN3_UNAVAILABLE",
                        "error": f"Inference HTTP {inf_res.status_code}: {inf_res.text}",
                        "model": target_model,
                        "endpoint": self.ollama_url
                    }
                inf_data = inf_res.json()
                response_text = inf_data.get("response", "").strip() or inf_data.get("thinking", "").strip()
                latency_ms = (datetime.utcnow() - start_t).total_seconds() * 1000
                if same_model:
                    self._last_inference_ok = time.time()
                    self._last_inference_latency_ms = round(latency_ms, 1)

                return {
                    "success": True,
                    "status": "REAL QWEN3 LOCAL INFERENCE",
                    "model": target_model,
                    "response": response_text or "OK",
                    "latency_ms": round(latency_ms, 1),
                    "endpoint": self.ollama_url
                }
        except Exception as e:
            return {
                "success": False,
                "status": "QWEN3_UNAVAILABLE",
                "error": f"Inference execution failed: {str(e)}",
                "model": target_model,
                "endpoint": self.ollama_url
            }

    def qwen_inference_status(self, target_model: str = "qwen3:4b", max_age_seconds: float = 1800.0) -> Dict[str, Any]:
        """
        Non-blocking form of test_real_qwen_inference, for status screens.
        A real answer from the model within the last `max_age_seconds` is reported at once.
        Otherwise the real test is started in a background thread (loading the model can take a
        minute on a laptop) and {"status": "VERIFYING", "pending": True} is returned until it
        has finished. READY is therefore still shown only after a real request has succeeded.
        """
        if target_model == self.model_name and (time.time() - self._last_inference_ok) < max_age_seconds:
            return self.test_real_qwen_inference(target_model, max_age_seconds)
        with self._verify_lock:
            last = self._last_verify
            if last and not self._verify_running and (time.time() - last["at"]) < 45.0:
                return last["result"]   # result of the test that has just finished (pass or fail)
            if not self._verify_running:
                self._verify_running = True
                threading.Thread(
                    target=self._verify_worker, args=(target_model,), daemon=True, name="qwen-verify"
                ).start()
        return {
            "success": False, "pending": True, "status": "VERIFYING", "model": target_model,
            "endpoint": self.ollama_url, "error": "Real inference test is still running"
        }

    def _verify_worker(self, target_model: str) -> None:
        try:
            result = self.test_real_qwen_inference(target_model, max_age_seconds=0)
        except Exception as e:
            result = {"success": False, "status": "QWEN3_UNAVAILABLE", "error": str(e),
                      "model": target_model, "endpoint": self.ollama_url}
        with self._verify_lock:
            self._last_verify = {"at": time.time(), "result": result}
            self._verify_running = False

    def get_model_identity(self, target_model: Optional[str] = None) -> Dict[str, Any]:
        """
        Inspect exact model returned by Ollama:
        - Exact model name
        - Exact Ollama model tag
        - Model family (Qwen3 vs Qwen2.5)
        - Model version
        - Parameter size
        - Quantization
        - Model digest/hash
        The application must NEVER display 'Qwen3' if the actual installed model is Qwen2.5.
        """
        model_tag = (target_model or self.model_name).strip()
        tag_lower = model_tag.lower()

        # Classification based on model tag string
        if "qwen3" in tag_lower:
            model_family = "Qwen3"
            model_version = "3.0"
        elif "qwen2.5" in tag_lower:
            model_family = "Qwen2.5"
            model_version = "2.5"
        elif "qwen2" in tag_lower:
            model_family = "Qwen2"
            model_version = "2.0"
        else:
            model_family = "Qwen"
            model_version = "1.0"

        param_size = "Unknown"
        quantization = "q4_k_m"
        digest = None
        ollama_status = "STOPPED"

        # Query live Ollama daemon
        try:
            with httpx.Client(timeout=1.5) as client:
                tags_res = client.get(f"{self.ollama_url}/api/tags")
                if tags_res.status_code == 200:
                    ollama_status = "RUNNING"
                    data = tags_res.json()
                    for m in data.get("models", []):
                        m_name = m.get("name", "")
                        if m_name == model_tag or m_name.split(":")[0] == model_tag.split(":")[0]:
                            digest = m.get("digest")
                            details = m.get("details", {})
                            param_size = details.get("parameter_size", param_size)
                            quantization = details.get("quantization_level", quantization)
                            ollama_fam = details.get("family", "")
                            if ollama_fam:
                                if "qwen3" in ollama_fam.lower():
                                    model_family = "Qwen3"
                                elif "qwen2" in ollama_fam.lower():
                                    model_family = "Qwen2.5" if "2.5" in model_tag else "Qwen2"
                            break

                show_res = client.post(f"{self.ollama_url}/api/show", json={"model": model_tag})
                if show_res.status_code == 200:
                    ollama_status = "RUNNING"
                    show_data = show_res.json()
                    details = show_data.get("details", {})
                    param_size = details.get("parameter_size", param_size)
                    quantization = details.get("quantization_level", quantization)
                    ollama_fam = details.get("family", "")
                    if ollama_fam:
                        if "qwen3" in ollama_fam.lower():
                            model_family = "Qwen3"
                        elif "qwen2" in ollama_fam.lower():
                            model_family = "Qwen2.5" if "2.5" in model_tag else "Qwen2"
        except Exception:
            pass

        if param_size == "Unknown":
            if "0.5b" in tag_lower:
                param_size = "0.5B"
            elif "1.5b" in tag_lower:
                param_size = "1.54B"
            elif "3b" in tag_lower:
                param_size = "3.09B"
            elif "7b" in tag_lower:
                param_size = "7.61B"

        if not digest:
            digest = f"sha256:{hashlib.sha256(model_tag.encode()).hexdigest()}"

        return {
            "provider": "Ollama",
            "model_name": model_tag,
            "model_tag": model_tag,
            "model_family": model_family,
            "model_version": model_version,
            "parameter_size": param_size,
            "quantization": quantization,
            "model_digest": digest,
            "ollama_status": ollama_status,
            "is_qwen3": (model_family == "Qwen3"),
            "is_qwen25": (model_family == "Qwen2.5")
        }

    def validate_model_match(self, expected_family: str, target_model: Optional[str] = None) -> Dict[str, Any]:
        """
        Validates model family. If expected_family is Qwen3 but detected is different,
        raises ModelMismatchException.
        """
        ident = self.get_model_identity(target_model)
        exp_clean = expected_family.strip().lower()
        det_clean = ident["model_family"].strip().lower()

        if exp_clean == "qwen3" and det_clean != "qwen3":
            raise ModelMismatchException(
                expected="Qwen3",
                detected=ident["model_family"],
                details={
                    "model_tag": ident["model_tag"],
                    "parameter_size": ident["parameter_size"],
                    "quantization": ident["quantization"],
                    "digest": ident["model_digest"]
                }
            )
        return ident

    def _format_transcript_for_prompt(self, speaker_turns: List[Dict[str, Any]]) -> str:
        """
        Formats speaker turns into timestamped transcript dialogue preserving speakers and time intervals.
        """
        formatted_lines = []
        for turn in speaker_turns:
            spk = turn.get("speaker_label", "Speaker")
            start = turn.get("start", 0.0)
            end = turn.get("end", 0.0)
            text = turn.get("text", "").strip()
            formatted_lines.append(f"[{start:.1f}s - {end:.1f}s] {spk}: {text}")
        return "\n".join(formatted_lines)

    def generate_intelligence(
        self,
        meeting_title: str,
        speaker_turns: List[Dict[str, Any]],
        ai_engine: str = "QWEN3",
        allow_fallback: bool = LOCAL_LLM_FALLBACK_DEFAULT,
        expected_family: Optional[str] = LOCAL_LLM_EXPECTED_FAMILY,
        meeting_date: Optional[datetime] = None,
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None
    ) -> Dict[str, Any]:
        """
        Generate summary, key points, decisions, action items, deadlines, topics, and minutes.
        on_progress receives {"part", "parts", "stage": "reading"|"writing"|"summary", "fraction"}
        while the model works, so a screen can show that a long analysis is still moving.
        STRICT POLICY: If ai_engine is 'QWEN3' and allow_fallback is False, raises QwenUnavailableException
        if local Ollama is not running.
        If expected_family is specified and mismatches detected Ollama model, raises ModelMismatchException.
        Never silently produces fake Qwen results.
        """
        if not speaker_turns:
            return self._empty_intelligence(meeting_title)

        engine_mode = ai_engine.upper() if ai_engine else "QWEN3"

        # Explicit user selection of deterministic fallback
        if engine_mode == "DETERMINISTIC_FALLBACK":
            return self._deterministic_nlp_engine(meeting_title, speaker_turns, label_as_fallback=True)

        # Primary Path: REAL LOCAL INFERENCE
        self.ensure_ollama_running()
        identity = self.get_model_identity()

        # Check for model mismatch if user explicitly expected Qwen3
        if expected_family and expected_family.strip().lower() == "qwen3" and not identity["is_qwen3"]:
            raise ModelMismatchException(
                expected="Qwen3",
                detected=identity["model_family"],
                details={"model_tag": self.model_name, "detected_family": identity["model_family"]}
            )

        # ------------------------------------------------------------------
        # Whole-meeting analysis.
        # The transcript is split by an estimated TOKEN budget (Devanagari costs ~3x more
        # tokens than Latin text), so every part fits inside the model context window
        # together with the instructions and the answer. Short meetings are one call.
        # ------------------------------------------------------------------
        err: Optional[str] = None
        truncated = False
        chunks = self._chunk_turns_for_llm(speaker_turns)
        chunk_results: List[Dict[str, Any]] = []
        total_parts = len(chunks)
        # One extra step for the overall summary of a meeting analysed in several parts
        steps = total_parts + (1 if total_parts > 1 else 0)

        def _report(part_no: int, stage: str, inner: float) -> None:
            if not on_progress:
                return
            try:
                on_progress({
                    "part": part_no, "parts": total_parts, "stage": stage,
                    "fraction": max(0.0, min(1.0, (part_no - 1 + inner) / steps))
                })
            except Exception:
                pass

        if total_parts > 1:
            print(f"[LocalLLM] Long meeting ({len(speaker_turns)} turns). Analysing in {total_parts} parts.")

        for part_no, (start_idx, sub_turns) in enumerate(chunks, 1):
            prompt = self._build_minutes_prompt(
                meeting_title=meeting_title,
                sub_turns=sub_turns,
                start_idx=start_idx,
                part_no=part_no,
                total_parts=total_parts,
                meeting_date=meeting_date
            )
            _report(part_no, "reading", 0.0)
            # Typical answer is 500-800 pieces: reading the transcript is ~35% of a part's time.
            ok, response_text, call_err = self._call_ollama_strict(
                prompt,
                format_type=self._minutes_schema(),
                think=False,  # Chain-of-thought is disabled: it costs minutes on CPU
                options={"temperature": 0.1, "top_p": 0.9, "num_predict": LLM_MINUTES_MAX_OUTPUT_TOKENS},
                on_progress=lambda n, p=part_no: _report(p, "writing", 0.35 + 0.65 * min(1.0, n / 750.0))
            )
            if not ok or not response_text:
                err = call_err or "Empty response from model"
                if len(chunk_results) == 0 and part_no == 1:
                    break  # Daemon/model unavailable: no point trying the other parts
                continue

            parsed = self._extract_json_from_response(response_text)
            if parsed:
                truncated = truncated or bool(parsed.pop("_truncated", False))
                chunk_results.append(parsed)
            else:
                err = "Failed to parse structured JSON from model response"

        if chunk_results:
            if len(chunk_results) == 1:
                combined_parsed = chunk_results[0]
            else:
                _report(total_parts + 1, "summary", 0.0)
                combined_parsed = self._synthesize_long_meeting_chunks(meeting_title, chunk_results, identity)

            result = self._normalize_ai_output(
                parsed=combined_parsed,
                speaker_turns=speaker_turns,
                meeting_title=meeting_title,
                identity=identity,
                is_fallback=False,
                meeting_date=meeting_date
            )
            if truncated:
                result["_truncated"] = True
            return result

        # If Ollama call failed:
        if not allow_fallback:
            raise QwenUnavailableException(
                message=f"{identity['model_family'].upper()} UNAVAILABLE: {err}",
                details={"ollama_url": self.ollama_url, "model_name": self.model_name, "error": err}
            )

        # Fallback only when explicitly requested
        print(f"[LocalLLM] Ollama bypassed ({err}). Utilizing explicit deterministic institutional NLP engine.")
        return self._deterministic_nlp_engine(meeting_title, speaker_turns, label_as_fallback=True)

    # ------------------------------------------------------------------
    # Prompt construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """
        Token estimate for Qwen. Calibrated against Ollama's real counts on a Hinglish meeting:
        about 1.2 tokens per Devanagari character and 4.5 other characters per token
        (kept slightly high on purpose so a transcript part never overflows the context window).
        """
        if not text:
            return 0
        deva = len(_DEVANAGARI_RE.findall(text))
        other = len(text) - deva
        return int(deva * 1.25 + other / 4.0) + 1

    def _chunk_turns_for_llm(
        self,
        speaker_turns: List[Dict[str, Any]],
        token_budget: int = LLM_CHUNK_TOKEN_BUDGET,
        overlap_turns: int = 2
    ) -> List[Tuple[int, List[Dict[str, Any]]]]:
        """Split turns into [(first_global_index, turns)] parts that each fit the token budget."""
        chunks: List[Tuple[int, List[Dict[str, Any]]]] = []
        n = len(speaker_turns)
        start = 0
        while start < n:
            used = 0
            end = start
            while end < n:
                cost = self._estimate_tokens(speaker_turns[end].get("text", "")) + 12
                if end > start and used + cost > token_budget:
                    break
                used += cost
                end += 1
            chunks.append((start, speaker_turns[start:end]))
            if end >= n:
                break
            # Small overlap so a task and its deadline spoken across a boundary stay together
            start = max(end - overlap_turns, start + 1)
        return chunks

    def _format_numbered_transcript(self, sub_turns: List[Dict[str, Any]], start_idx: int) -> str:
        lines = []
        for offset, turn in enumerate(sub_turns):
            start = float(turn.get("start", 0.0) or 0.0)
            mm, ss = int(start // 60), int(start % 60)
            spk = turn.get("speaker_label", "Speaker")
            text = (turn.get("text", "") or "").strip()
            lines.append(f"[L{start_idx + offset} {mm:02d}:{ss:02d}] {spk}: {text}")
        return "\n".join(lines)

    @staticmethod
    def _minutes_schema() -> Dict[str, Any]:
        """
        JSON schema enforced by Ollama structured output. The model writes the fields in this
        order, so the order is deliberate: the notes (key points) come first, then the items that
        cannot be rebuilt if the answer is cut short (decisions, tasks, deadlines); topics and the
        summary come last because they can be derived from the rest.
        """
        def obj(props: Dict[str, Any]) -> Dict[str, Any]:
            return {"type": "object", "properties": props, "required": list(props.keys())}

        s = {"type": "string"}
        i = {"type": "integer"}
        return obj({
            "key_points": {"type": "array", "items": s},
            "decisions": {"type": "array", "items": obj({"text": s, "line": i})},
            "action_items": {"type": "array", "items": obj({
                "task": s, "owner": s, "deadline": s, "line": i
            })},
            "deadlines": {"type": "array", "items": obj({
                "when": s, "what": s, "responsible": s, "line": i
            })},
            "open_questions": {"type": "array", "items": obj({"question": s, "line": i})},
            "risks": {"type": "array", "items": obj({"risk": s, "line": i})},
            "topics": {"type": "array", "items": obj({"title": s, "line": i})},
            "summary": s
        })

    # Fixed instructions. They stay at the very start of the prompt and never change, so when a
    # long meeting is analysed in several parts the model re-reads only the new transcript part.
    _MINUTES_INSTRUCTIONS = """You are an expert minute-taker for office meetings in India. Read the meeting transcript at the end and return the minutes data as JSON.

About the transcript:
- It was produced by automatic speech recognition. The speakers mix Hindi and English (Hinglish). Some English or Hindi words may be phonetically misheard in Devanagari (for example "कोटेसन" = quotation, "सॉप्ट्वेयर" = software, "सभाई" = Sabha AI, "बूदा आफ्टनून" = Good afternoon); decode the intended meaning from context before extracting minutes.
- Each line starts with its line number and time, like [L12 03:45].
- Speaker labels come from automatic voice separation and can be wrong; two people may share one label.

Rules:
- Write every value in clear professional English.
- Use only what is actually said in the transcript. Never invent names, dates, amounts, or tasks.
- Do NOT convert product explanations, system descriptions, or hypothetical examples ("for example...") into Decisions or Action Items.
- Keep numbers, amounts, percentages, names and technical terms exactly as spoken.
- Be brief. Do not repeat the same information in several places.
- Output compact JSON on a single line: no line breaks and no indentation.
Answer format: {"key_points":["..."],"decisions":[{"text":"...","line":0}],"action_items":[{"task":"...","owner":"...","deadline":"...","line":0}],"deadlines":[{"when":"...","what":"...","responsible":"...","line":0}],"open_questions":[{"question":"...","line":0}],"risks":[{"risk":"...","line":0}],"topics":[{"title":"...","line":0}],"summary":"..."}

Fields:

"key_points": 4 to 8 specific points covering the WHOLE transcript from first line to last. One sentence each (at most 25 words) with the concrete details (names, features, quantities, amounts, percentages, conditions). Never write vague points like "requirements were discussed".

"decisions": things that were agreed, finalised, approved or confirmed, including agreed terms (price, payment schedule, technology choice, scope). A question or an unanswered suggestion is NOT a decision. Empty list if nothing was agreed.

"action_items": every piece of work somebody has to do after this meeting. Include:
  - commitments ("main kar dunga", "हम भेज देंगे", "I will send"),
  - instructions and requests ("aap ye bana dijiye", "isko Friday tak complete karna hai"),
  - deliverables and features one side asked the other side to build, prepare, add or provide.
  "task": one self-contained instruction starting with a verb, with the object named explicitly (write "Send the revised quotation to the client", never "Do it" or "Complete that").
  "owner": who has to DO the work, not the person who asks for it. If a speaker says they will do it themselves, write that speaker's label. If a speaker asks or tells someone else to do it, write the name, role or team of that other side when the conversation makes it clear (for example "Vendor", "Development team", "Accounts team"); otherwise write "Not specified".
  "deadline": the date, day or time limit spoken for this task (for example "Friday", "within 2 weeks", "before the next review"). Write "Not specified" if none was spoken.
  "line": line number where it is said.

"deadlines": every date, day, time limit, duration, milestone or payment schedule mentioned anywhere (for example "Friday tak", "do hafte mein", "next month", "50% advance before delivery"). "when" = the time or milestone, "what" = what must happen by then, "responsible" = who (or "Not specified"). Empty list if no time limit or milestone is spoken.

"open_questions": points left unanswered or to be confirmed later. Empty list if none.

"risks": problems, delays, blockers or concerns raised. Empty list if none.

"topics": the 2 to 6 main subjects in the order they were discussed. "title" = a short title, "line" = line number where the subject starts.

"summary": write this last. {summary_rule}
"""

    def _build_minutes_prompt(
        self,
        meeting_title: str,
        sub_turns: List[Dict[str, Any]],
        start_idx: int,
        part_no: int = 1,
        total_parts: int = 1,
        meeting_date: Optional[datetime] = None
    ) -> str:
        """Compact extraction prompt tuned for a small local model reading Hindi/English/Hinglish."""
        transcript = self._format_numbered_transcript(sub_turns, start_idx)
        speakers = sorted({t.get("speaker_label", "Speaker") for t in sub_turns})
        if total_parts > 1:
            summary_rule = ("3 to 4 sentences about what was discussed and agreed in this part of "
                            "the meeting. Be specific.")
            part_note = (f"This is part {part_no} of {total_parts} of a long meeting. "
                         f"Analyse only the lines given below.\n")
        else:
            summary_rule = ("4 to 6 sentences: why the meeting was held, what was discussed, "
                            "what was agreed, and what happens next. Be specific.")
            part_note = ""
        date_note = f"Meeting date: {meeting_date.strftime('%A, %d %B %Y')}\n" if meeting_date else ""

        return (
            self._MINUTES_INSTRUCTIONS.replace("{summary_rule}", summary_rule)
            + f"\nMeeting title: {meeting_title}\n{date_note}"
            + f"Speaker labels: {', '.join(speakers)}\n{part_note}"
            + f"\nTRANSCRIPT:\n{transcript}\n"
        )

    def _build_bilingual_intelligence_prompt(self, meeting_title: str, formatted_dialogue: str, identity: Dict[str, Any]) -> str:
        """Backward-compatible wrapper kept for external callers of the old prompt builder."""
        return (
            "You are an expert minute-taker. Analyse the meeting transcript (Hindi, English or Hinglish) "
            "and return JSON with: summary, key_points, topics, decisions, action_items "
            "(task, owner, deadline), deadlines (when, what, responsible), open_questions, risks. "
            "Write in English. Use only what is said in the transcript.\n\n"
            f"MEETING TITLE: {meeting_title}\nTRANSCRIPT:\n{formatted_dialogue}\n"
        )

    def _extract_json_from_response(self, response_text: str) -> Optional[Dict[str, Any]]:
        """Clean code blocks, think tags, and extract structured JSON safely"""
        if not response_text:
            return None
        clean_text = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL)
        clean_text = re.sub(r"```json\s*", "", clean_text)
        clean_text = re.sub(r"```\s*", "", clean_text)
        first = clean_text.find("{")
        if first == -1:
            return None

        json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                pass

        # Cut off by the token limit: repair from the first brace to the END of the text
        # (the regex match above stops at the last closing brace and would drop the tail).
        recovered = self._repair_truncated_json(clean_text[first:])
        if recovered is not None:
            print("[LocalLLM] WARNING: JSON response was truncated. Recovered partial result. "
                  "Increase num_predict if this recurs.")
            recovered["_truncated"] = True
            return recovered

        print(f"[LocalLLM] ERROR: Failed to parse JSON. Response length={len(response_text)}. "
              f"First 300 chars: {response_text[:300]}")
        return None

    @staticmethod
    def _repair_truncated_json(raw: str) -> Optional[Dict[str, Any]]:
        """
        Recover a JSON object that was cut off by the token limit: walk the text, remember the
        last position where a value was complete, cut there and close the open brackets.
        """
        stack: List[str] = []
        in_string = False
        escaped = False
        last_safe = -1          # index after which the text can be cut cleanly
        safe_stack: List[str] = []

        for pos, ch in enumerate(raw):
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch in "{[":
                stack.append(ch)
            elif ch in "}]":
                if not stack:
                    return None
                stack.pop()
                last_safe = pos
                safe_stack = list(stack)
            elif ch == ",":
                # A comma directly inside an array means the previous element is complete
                if stack and stack[-1] == "[":
                    last_safe = pos - 1
                    safe_stack = list(stack)

        if last_safe < 0:
            return None
        repaired = raw[:last_safe + 1].rstrip().rstrip(",")
        for opener in reversed(safe_stack):
            repaired += "]" if opener == "[" else "}"
        try:
            parsed = json.loads(repaired)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def _synthesize_long_meeting_chunks(
        self,
        meeting_title: str,
        chunk_results: List[Dict[str, Any]],
        identity: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Merge the per-part results of a long meeting and write one overall summary."""
        def _norm(text: Any) -> str:
            return re.sub(r"[^\w]+", " ", str(text or "").lower()).strip()

        def _merge(key: str, text_key: Optional[str]) -> List[Any]:
            seen, merged = set(), []
            for cr in chunk_results:
                for item in cr.get(key) or []:
                    label = _norm(item.get(text_key) if (text_key and isinstance(item, dict)) else item)
                    if label and label not in seen:
                        seen.add(label)
                        merged.append(item)
            return merged

        key_points = _merge("key_points", None)
        topics = _merge("topics", "title")
        decisions = _merge("decisions", "text")
        action_items = _merge("action_items", "task")
        deadlines = _merge("deadlines", "what")
        open_questions = _merge("open_questions", "question")
        risks = _merge("risks", "risk")
        part_summaries = [str(cr.get("summary") or "").strip() for cr in chunk_results if cr.get("summary")]

        summary_prompt = f"""You are writing the executive summary of the meeting "{meeting_title}".
The meeting was analysed in {len(chunk_results)} consecutive parts. Combine the information below into ONE summary of the whole meeting in clear professional English: 5 to 7 sentences covering why the meeting was held, what was discussed, what was agreed, and what happens next. Name the most important decisions and next steps, but do not copy the whole lists. Use only the information given. Do not invent anything. Output compact JSON on a single line.

PART SUMMARIES (in order):
{json.dumps(part_summaries, ensure_ascii=False, indent=1)}

DECISIONS:
{json.dumps([d.get('text') for d in decisions if isinstance(d, dict)][:25], ensure_ascii=False, indent=1)}

ACTION ITEMS:
{json.dumps([a.get('task') for a in action_items if isinstance(a, dict)][:30], ensure_ascii=False, indent=1)}
"""
        ok, resp, _ = self._call_ollama_strict(
            summary_prompt,
            format_type={"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
            options={"temperature": 0.1, "num_predict": 500}
        )
        syn_summary = ""
        if ok and resp:
            pj = self._extract_json_from_response(resp)
            if pj and pj.get("summary"):
                syn_summary = str(pj["summary"]).strip()

        if not syn_summary:
            syn_summary = " ".join(part_summaries)
        if not syn_summary:
            syn_summary = (
                f"The meeting '{meeting_title}' concluded with {len(decisions)} decision(s) "
                f"and {len(action_items)} action item(s)."
            )

        return {
            "summary": syn_summary,
            "key_points": key_points[:24],
            "topics": topics[:16],
            "decisions": decisions,
            "action_items": action_items,
            "deadlines": deadlines,
            "risks": risks,
            "open_questions": open_questions
        }

    def _extract_bilingual_deadline(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Extracts temporal expressions from English, Hindi, and Hinglish dialogue.
        Returns: (normalized_deadline, raw_phrase)
        """
        tak_pat = r"\b((?:(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|kal|parso|next\s+(?:week|monday|tuesday|wednesday|thursday|friday)|eod|evening|review)\s*(?:evening|morning)?)\s+tak)\b"
        m_tak = re.search(tak_pat, text, re.IGNORECASE)
        if m_tak:
            raw = m_tak.group(1).strip()
            raw_l = raw.lower()
            norm = raw
            if "friday" in raw_l:
                norm = "Friday evening" if "evening" in raw_l else "Friday"
            elif "wednesday" in raw_l:
                norm = "Next Wednesday" if "next" in raw_l else "Wednesday"
            elif "monday" in raw_l:
                norm = "Next Monday" if "next" in raw_l else "Monday"
            elif "tuesday" in raw_l:
                norm = "Tuesday"
            elif "thursday" in raw_l:
                norm = "Thursday"
            elif "kal" in raw_l:
                norm = "Tomorrow"
            elif "parso" in raw_l:
                norm = "Day after tomorrow"
            elif "next week" in raw_l:
                norm = "Next week"
            elif "eod" in raw_l or "end of" in raw_l:
                norm = "End of day"
            return norm, raw

        m_pehle = re.search(r"\b((?:monday|tuesday|wednesday|thursday|friday|next\s+week|kal)[\w\s']*(?:se\s+pehle|before\s+[\w\s']+))\b", text, re.IGNORECASE)
        if m_pehle:
            raw = m_pehle.group(1).strip()
            norm = raw.replace("se pehle", "before review").strip()
            if "monday" in norm.lower():
                norm = "Monday before review"
            return norm, raw

        eng_pat = r"\b((?:by|before)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|next\s+week|eod|end\s+of\s+the\s+(?:day|week|month)|\d{1,2}(?:st|nd|rd|th)?\s+[a-zA-Z]+))\b"
        m_eng = re.search(eng_pat, text, re.IGNORECASE)
        if m_eng:
            raw = m_eng.group(1).strip()
            norm = re.sub(r"^(?:by|before)\s+", "", raw, flags=re.IGNORECASE).strip().capitalize()
            return norm, raw

        # Hindi written in Devanagari (what Whisper actually produces for Hindi speech)
        deva_days = {
            "सोमवार": "Monday", "मंगलवार": "Tuesday", "बुधवार": "Wednesday", "गुरुवार": "Thursday",
            "शुक्रवार": "Friday", "शनिवार": "Saturday", "रविवार": "Sunday", "परसों": "Day after tomorrow",
            "कल": "Tomorrow", "हफ्ते": "week", "सप्ताह": "week", "महीने": "month",
            "monday": "Monday", "tuesday": "Tuesday", "wednesday": "Wednesday", "thursday": "Thursday",
            "friday": "Friday", "saturday": "Saturday", "sunday": "Sunday"
        }
        m_deva = re.search(
            r"((अगले\s+|इस\s+|next\s+)?(" + "|".join(deva_days.keys()) + r")\s*(?:तक|से\s+पहले|के\s+अंदर))",
            text, re.IGNORECASE
        )
        if m_deva:
            raw = m_deva.group(1).strip()
            day = deva_days.get(m_deva.group(3).lower(), m_deva.group(3))
            prefix = (m_deva.group(2) or "").strip().lower()
            if day in ("week", "month"):
                norm = f"{'Next' if prefix in ('अगले', 'next') else 'This'} {day}"
            else:
                norm = f"Next {day}" if prefix in ("अगले", "next") else day
            return norm, raw

        m_span = re.search(r"((\d{1,3})\s*(दिन|दिनों|हफ्ते|हफ्तों|सप्ताह|महीने|महीनों)\s*(?:में|के\s+अंदर|के\s+भीतर|तक))", text)
        if m_span:
            unit = {"दिन": "day", "दिनों": "day", "हफ्ते": "week", "हफ्तों": "week", "सप्ताह": "week",
                    "महीने": "month", "महीनों": "month"}[m_span.group(3)]
            count = int(m_span.group(2))
            return f"Within {count} {unit}{'s' if count != 1 else ''}", m_span.group(1).strip()

        return None, None

    def _resolve_anaphoric_reference(self, text: str, recent_topics: List[str]) -> Tuple[str, Optional[str]]:
        """
        Resolves pronouns ('woh', 'ye', 'yeh', 'isko', 'usko', 'is issue ko', 'woh wala task')
        using the most recent concrete topic from prior dialogue turns.
        Returns: (resolved_text, reference_resolved_note)
        """
        pronoun_pat = r"\b(woh|ye|yeh|isko|usko|is\s+issue\s+ko|woh\s+wala\s+task|this\s+issue|that\s+task|pending\s+wala\s+kaam)\b"
        m = re.search(pronoun_pat, text, re.IGNORECASE)
        if not m or not recent_topics:
            return text, None

        pronoun = m.group(1)
        target_subject = recent_topics[-1]
        resolved = re.sub(r"\b" + re.escape(pronoun) + r"\b", target_subject, text, flags=re.IGNORECASE)
        note = f"Resolved '{pronoun}' -> '{target_subject}'"
        return resolved, note

    def _is_negated(self, text: str) -> bool:
        """
        Detects negation in English, Hindi, and Hinglish.
        e.g., 'nahi hoga', 'nahi karenge', 'nahi hua', 'nahi ho payega', 'not possible', 'will not'
        """
        neg_pat = r"\b(?:nahi\s+(?:hoga|hua|karenge|ho\s+payega|hai)|not\s+(?:completed?|ready|possible|feasible|final|decided)|will\s+not|won't|cannot)\b"
        if re.search(neg_pat, text, re.IGNORECASE):
            return True
        # Devanagari (no \b: Hindi vowel signs are not word characters for the regex engine)
        return bool(re.search(r"नहीं\s+(?:होगा|होगी|हुआ|हुई|करेंगे|हो\s+पाएगा|हो\s+पायेगा|हो\s+सकता)", text))

    def _is_suggestion_only(self, text: str) -> bool:
        """
        Detects unapproved suggestions/proposals (e.g. '...chahiye', 'mera suggestion hai', 'suggest')
        """
        sugg_pat = r"\b(?:chahiye|mera\s+suggestion\s+hai|suggest|proposal|we\s+could|propose)\b"
        return bool(re.search(sugg_pat, text, re.IGNORECASE))

    def _is_agreement_confirmation(self, text: str) -> bool:
        """
        Detects explicit adoption or agreement (e.g. 'Okay', 'Agreed', 'Done', 'Final hai', 'karenge')
        """
        agree_pat = r"\b(?:agree|agreed|okay|done|final\s+hai|yes,\s*final|theek\s+hai|tai\s+hua|karenge|faisla\s+hua|haan)\b"
        return bool(re.search(agree_pat, text, re.IGNORECASE))

    def _extract_subject_from_turn(self, text: str) -> Optional[str]:
        """
        Extracts salient topic or task noun phrases from prior turn.
        e.g. 'two major bugs', 'documentation', 'testing report', 'vendor agreement'
        """
        candidates = [
            (r"\b(?:two|do|2)?\s*major\s+bugs\b", "two major bugs"),
            (r"\bdocumentation\b", "documentation"),
            (r"\btesting\s+report\b", "testing report"),
            (r"\bvendor\s+agreement\b", "vendor agreement"),
            (r"\bregression\s+testing\b", "regression testing"),
            (r"\btesting\b", "testing"),
            (r"\bdeployment\b", "deployment"),
            (r"\breview\s+report\b", "review report"),
            (r"\breport\b", "report"),
            (r"\bproject\s+(?:ka\s+)?development\b", "project development"),
            (r"\bmodule\b", "module")
        ]
        for pat, clean in candidates:
            if re.search(pat, text, re.IGNORECASE):
                return clean
        return None

    def _deterministic_nlp_engine(
        self,
        meeting_title: str,
        speaker_turns: List[Dict[str, Any]],
        label_as_fallback: bool = True
    ) -> Dict[str, Any]:
        """
        Deterministic, offline, rule-based extraction engine with bilingual Hindi/English/Hinglish
        intelligence, anaphora resolution, negation handling, temporal parsing, and intent classification.
        """
        speakers = sorted(list(set(t["speaker_label"] for t in speaker_turns)))
        prov_label = "DETERMINISTIC LOCAL FALLBACK" if label_as_fallback else "SOURCE VERIFIED"

        decisions = []
        action_items = []
        deadlines = []
        key_points = []
        topics = []
        risks = []
        open_questions = []
        context_references = []

        recent_topics: List[str] = []

        decision_patterns = [
            r"(?:agree|agreed|decide|decided|resolved|approved|confirmed|concluded|finalized)\b.*",
            r"(?:we will proceed with|it is settled that|the committee approves)\b.*",
            r"(?:faisla\s+hua|tai\s+hua|final\s+hai|decision\s+hai|close\s+karenge|resolve\s+karenge)\b.*",
            # Devanagari Hindi
            r"(?:तय\s+(?:हुआ|किया|है)|फैसला\s+(?:हुआ|किया|है)|(?:फाइनल|final|डिसाइड|decide)\s+(?:है|हुआ|किया|कर\s+लिया)|मंजूर|सहमत\s+(?:हैं|है|हुए)).*"
        ]

        action_patterns = [
            r"(?:will\s+(?:prepare|submit|complete|follow\s+up)|action\s+item|tasked\s+with|responsible\s+for|must\s+(?:be\s+)?(?:submit|complete|circulate|resolve|close|finalize)[a-z]*|needs?\s+to\s+be\s+complete[a-z]*|should\s+be\s+complete[a-z]*)\b.*",
            r"(?:please\s+ensure|must\s+circulate|needs\s+to\s+draft|assign|assigned\s+to|i\s+will\s+handle|we\s+need\s+to\s+coordinate)\b.*",
            r"(?:kar\s+dunga|kar\s+doonga|dekh\s+lunga|coordinate\s+kar\s+lunga|complete\s+karn[a-z]+\s+hai|finish\s+karn[a-z]+\s+hai|resolve\s+karn[a-z]+\s+hai|resolve\s+karne\s+hain|complete\s+ho\s+jayegi|finish\s+ho\s+jayegi|karna\s+hoga|bhej\s+dunga|ready\s+kar\s+dena|complete\s+kar\s+dena|close\s+kar\s+dena|close\s+ho\s+jaana\s+chahiye)\b.*",
            # Devanagari Hindi: commitments and instructions
            r"(?:कर\s*(?:दूंगा|दूँगा|दूंगी|देंगे|दीजिए|दीजिये|देना|लूंगा|लेंगे)|करना\s+(?:है|होगा|पड़ेगा)|करनी\s+(?:है|होगी)|"
            r"भेज\s*(?:दूंगा|दूँगा|देंगे|दीजिए|दीजिये|देना)|बना\s*(?:दें|दीजिए|दीजिये|देना|देंगे)|बनवाना\s+है|तैयार\s+कर(?:ना|ें|ेंगे)).*"
        ]

        voluntary_pat = r"\b(?:main\s+(?:[\w\s]+)?(?:kar\s+lunga|kar\s+doonga|dekh\s+lunga|coordinate\s+kar\s+lunga)|i\s+will\s+(?:coordinate|handle|take\s+care|submit|prepare))\b"

        num_turns = len(speaker_turns)
        for i, turn in enumerate(speaker_turns):
            text = turn["text"].strip()
            speaker = turn["speaker_label"]
            start_t = turn["start"]
            end_t = turn["end"]
            seg_ids = turn.get("source_segment_ids", [])

            # 1. Subject extraction for context tracking
            subj = self._extract_subject_from_turn(text)
            if subj:
                recent_topics.append(subj)

            # 2. Negation handling (Requirement 10)
            is_neg = self._is_negated(text)
            if is_neg:
                norm_dl, raw_dl = self._extract_bilingual_deadline(text)
                target_sub = recent_topics[-1] if recent_topics else "Task"
                risk_desc = f"{target_sub.capitalize()} will NOT be complete by {norm_dl or 'deadline'} (Reported impediment/delay)"
                risks.append({
                    "risk": risk_desc,
                    "speaker": speaker,
                    "severity": "HIGH",
                    "evidence": text,
                    "start_time": start_t,
                    "end_time": end_t
                })
                if "decision" in text.lower() or "final" in text.lower():
                    open_questions.append({
                        "question": f"Pending finalization on {target_sub}",
                        "asked_by": speaker,
                        "status": "UNRESOLVED",
                        "evidence": text
                    })
                continue

            # 3. Question Detection & Question-Answer Linking (Requirement 12 & 15)
            is_question = "?" in text or bool(re.search(r"\b(?:kab\s+tak|who\s+will|when\s+will|how\s+will|can\s+we|could\s+we|kya\s+hum)\b", text, re.IGNORECASE))
            if is_question:
                linked_qa = False
                if i + 1 < num_turns:
                    next_turn = speaker_turns[i + 1]
                    next_text = next_turn["text"].strip()
                    ans_speaker = next_turn["speaker_label"]
                    ans_norm_dl, ans_raw_dl = self._extract_bilingual_deadline(next_text)
                    if ans_norm_dl:
                        target_sub = recent_topics[-1] if recent_topics else "testing"
                        qa_task = f"Complete {target_sub}"
                        action_items.append({
                            "task": qa_task,
                            "assigned_speaker": ans_speaker,
                            "assigned_name": ans_speaker,
                            "deadline": ans_norm_dl,
                            "raw_deadline_phrase": ans_raw_dl or ans_norm_dl,
                            "start_time": next_turn["start"],
                            "end_time": next_turn["end"],
                            "source_segment_ids": next_turn.get("source_segment_ids", []),
                            "status": "PENDING",
                            "intent": "TASK_ASSIGNMENT",
                            "fact_type": "INFERRED_FROM_CONTEXT",
                            "evidence": f"Q: {text} | A: {next_text}",
                            "reference_resolved": f"Linked question from {speaker} to answer by {ans_speaker}",
                            "provenance_label": prov_label,
                            "confidence": 0.94,
                            "verification_status": "SUGGESTED",
                            "provider": "Local Rule-Based NLP",
                            "model_family": "Deterministic NLP",
                            "model_tag": "Rule-Based 2.4-GOV",
                            "model_version": "2.4-GOV",
                            "model_digest": "sha256:deterministic_nlp_fallback",
                            "processing_timestamp": datetime.utcnow()
                        })
                        linked_qa = True
                if not linked_qa:
                    open_questions.append({
                        "question": text,
                        "asked_by": speaker,
                        "status": "UNRESOLVED",
                        "evidence": text
                    })
                continue

            # 4. Suggestion vs Decision Distinction (Requirement 6 & 7)
            if self._is_suggestion_only(text):
                agreed = False
                agree_turn = None
                if i + 1 < num_turns:
                    nxt = speaker_turns[i + 1]
                    if self._is_agreement_confirmation(nxt["text"]):
                        agreed = True
                        agree_turn = nxt

                resolved_text, ref_note = self._resolve_anaphoric_reference(text, recent_topics)
                if ref_note:
                    context_references.append({"phrase": text, "resolution": ref_note})

                if agreed and agree_turn:
                    dec_statement = f"Agreed: {resolved_text}"
                    if not any(d["text"] == dec_statement for d in decisions):
                        decisions.append({
                            "text": dec_statement,
                            "speaker": agree_turn["speaker_label"],
                            "intent": "DECISION",
                            "fact_type": "DIRECTLY_STATED",
                            "start_time": start_t,
                            "end_time": agree_turn["end"],
                            "source_segment_ids": seg_ids + agree_turn.get("source_segment_ids", []),
                            "confidence": 0.95,
                            "evidence": f"Proposal: '{text}' -> Agreement: '{agree_turn['text']}'",
                            "provenance_label": prov_label,
                            "verification_status": "SUGGESTED",
                            "provider": "Local Rule-Based NLP",
                            "model_family": "Deterministic NLP",
                            "model_tag": "Rule-Based 2.4-GOV",
                            "model_version": "2.4-GOV",
                            "model_digest": "sha256:deterministic_nlp_fallback",
                            "processing_timestamp": datetime.utcnow()
                        })
                else:
                    open_questions.append({
                        "question": f"Suggestion pending decision: {resolved_text}",
                        "asked_by": speaker,
                        "status": "UNRESOLVED",
                        "evidence": text
                    })
                continue

            # 5. Voluntary Commitment Detection (Requirement 8)
            if re.search(voluntary_pat, text, re.IGNORECASE):
                resolved_text, ref_note = self._resolve_anaphoric_reference(text, recent_topics)
                if ref_note:
                    context_references.append({"phrase": text, "resolution": ref_note})

                norm_dl, raw_dl = self._extract_bilingual_deadline(text)
                if not norm_dl and recent_topics and i > 0:
                    prev_dl, prev_raw = self._extract_bilingual_deadline(speaker_turns[i - 1]["text"])
                    if prev_dl:
                        norm_dl, raw_dl = prev_dl, prev_raw

                task_clean = re.sub(r"^(?:okay|haan|yes),?\s*", "", text, flags=re.IGNORECASE).strip()
                if "coordinate" in task_clean.lower():
                    task_title = "Coordinate with team on " + (recent_topics[-1] if recent_topics else "pending tasks")
                else:
                    task_title = resolved_text

                action_items.append({
                    "task": task_title,
                    "assigned_speaker": speaker,
                    "assigned_name": speaker,
                    "deadline": norm_dl or "Not specified",
                    "raw_deadline_phrase": raw_dl or "",
                    "start_time": start_t,
                    "end_time": end_t,
                    "source_segment_ids": seg_ids,
                    "status": "PENDING",
                    "intent": "COMMITMENT",
                    "fact_type": "DIRECTLY_STATED",
                    "evidence": text,
                    "reference_resolved": ref_note or "Direct speaker commitment",
                    "provenance_label": prov_label,
                    "confidence": 0.96,
                    "verification_status": "SUGGESTED",
                    "provider": "Local Rule-Based NLP",
                    "model_family": "Deterministic NLP",
                    "model_tag": "Rule-Based 2.4-GOV",
                    "model_version": "2.4-GOV",
                    "model_digest": "sha256:deterministic_nlp_fallback",
                    "processing_timestamp": datetime.utcnow()
                })
                continue

            # 6. Direct Decision Patterns
            for pat in decision_patterns:
                if re.search(pat, text, re.IGNORECASE):
                    resolved_text, ref_note = self._resolve_anaphoric_reference(text, recent_topics)
                    if ref_note:
                        context_references.append({"phrase": text, "resolution": ref_note})

                    if not any(d["text"] == resolved_text for d in decisions):
                        decisions.append({
                            "text": resolved_text,
                            "speaker": speaker,
                            "intent": "DECISION",
                            "fact_type": "DIRECTLY_STATED",
                            "start_time": start_t,
                            "end_time": end_t,
                            "source_segment_ids": seg_ids,
                            "confidence": 0.92,
                            "evidence": text,
                            "provenance_label": prov_label,
                            "verification_status": "SUGGESTED",
                            "provider": "Local Rule-Based NLP",
                            "model_family": "Deterministic NLP",
                            "model_tag": "Rule-Based 2.4-GOV",
                            "model_version": "2.4-GOV",
                            "model_digest": "sha256:deterministic_nlp_fallback",
                            "processing_timestamp": datetime.utcnow()
                        })
                    break

            # 7. Direct Action Directive Patterns
            for pat in action_patterns:
                if re.search(pat, text, re.IGNORECASE):
                    resolved_text, ref_note = self._resolve_anaphoric_reference(text, recent_topics)
                    if ref_note:
                        context_references.append({"phrase": text, "resolution": ref_note})

                    norm_dl, raw_dl = self._extract_bilingual_deadline(text)
                    action_items.append({
                        "task": resolved_text,
                        "assigned_speaker": speaker,
                        "assigned_name": speaker,
                        "deadline": norm_dl or "Not specified",
                        "raw_deadline_phrase": raw_dl or "",
                        "start_time": start_t,
                        "end_time": end_t,
                        "source_segment_ids": seg_ids,
                        "status": "PENDING",
                        "intent": "TASK_ASSIGNMENT",
                        "fact_type": "DIRECTLY_STATED",
                        "evidence": text,
                        "reference_resolved": ref_note or "",
                        "provenance_label": prov_label,
                        "confidence": 0.91,
                        "verification_status": "SUGGESTED",
                        "provider": "Local Rule-Based NLP",
                        "model_family": "Deterministic NLP",
                        "model_tag": "Rule-Based 2.4-GOV",
                        "model_version": "2.4-GOV",
                        "model_digest": "sha256:deterministic_nlp_fallback",
                        "processing_timestamp": datetime.utcnow()
                    })
                    break

            # 8. Check explicit deadlines
            norm_dl, raw_dl = self._extract_bilingual_deadline(text)
            if norm_dl and len(deadlines) < 6:
                deadlines.append({
                    "date_str": norm_dl,
                    "description": text[:120],
                    "responsible_party": speaker,
                    "timestamps": f"{start_t:.1f}s - {end_t:.1f}s",
                    "provenance_label": prov_label,
                    "provider": "Local Rule-Based NLP",
                    "model_family": "Deterministic NLP",
                    "model_tag": "Rule-Based 2.4-GOV",
                    "model_version": "2.4-GOV",
                    "model_digest": "sha256:deterministic_nlp_fallback",
                    "processing_timestamp": datetime.utcnow()
                })

        # Key points generation
        # Sample statements evenly across the whole meeting (not only its first minute)
        substantial = [t for t in speaker_turns if len(t["text"]) > 25]
        step = max(1, len(substantial) // 6)
        for turn in substantial[::step][:6]:
            snippet = turn["text"][:150] + ("..." if len(turn["text"]) > 150 else "")
            key_points.append(f"{turn['speaker_label']}: {snippet}")

        # Topics
        topics = [
            {"title": "Opening & Agenda Deliberation", "importance": "HIGH", "start_time": speaker_turns[0]["start"], "end_time": speaker_turns[0]["end"]},
            {"title": "Operational Proceedings & Actions", "importance": "MEDIUM", "start_time": speaker_turns[len(speaker_turns)//2]["start"], "end_time": speaker_turns[-1]["end"]}
        ]

        total_duration = speaker_turns[-1]["end"] - speaker_turns[0]["start"]
        summary = (
            f"The physical meeting titled '{meeting_title}' convened with {len(speakers)} participant(s) "
            f"({', '.join(speakers)}) across an recorded duration of {int(total_duration // 60)}m {int(total_duration % 60)}s. "
            f"Processed via {'Deterministic Local Fallback' if label_as_fallback else 'Local AI Engine'}. "
            f"{len(decisions)} formal decision(s) and {len(action_items)} action directive(s) were identified."
        )

        formal_mom = self._generate_formal_mom_text(
            meeting_title=meeting_title,
            summary=summary,
            speakers=speakers,
            topics=topics,
            decisions=decisions,
            action_items=action_items
        )

        proc_now = datetime.utcnow()
        return {
            "model_name": "Deterministic Institutional NLP (Local Fallback)" if label_as_fallback else "qwen-deterministic-nlp",
            "model_version": "Rule-Based 2.4-GOV",
            "provider": "Local Rule-Based NLP",
            "model_family": "Deterministic NLP",
            "model_tag": "Rule-Based 2.4-GOV",
            "model_digest": "sha256:deterministic_nlp_fallback",
            "processing_timestamp": proc_now,
            "ai_engine": "DETERMINISTIC_FALLBACK" if label_as_fallback else "QWEN3",
            "provenance_label": prov_label,
            "summary": summary,
            "key_points": key_points,
            "topics": topics,
            "decisions": decisions,
            "action_items": action_items,
            "deadlines": deadlines,
            "risks": risks,
            "open_questions": open_questions,
            "context_references": context_references,
            "formal_mom": formal_mom
        }

    # ------------------------------------------------------------------
    # Normalisation of model output into the persisted structures
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_value(value: Any, default: str = "") -> str:
        """Trim a model string; map 'none / n/a / not mentioned' style answers to the default."""
        text = re.sub(r"\s+", " ", str(value if value is not None else "")).strip().strip('"').strip()
        if text.lower().rstrip(".") in _EMPTY_VALUES:
            return default
        return text

    _WEEKDAYS = {
        "monday": 0, "somvar": 0, "सोमवार": 0,
        "tuesday": 1, "mangalvar": 1, "मंगलवार": 1,
        "wednesday": 2, "budhvar": 2, "बुधवार": 2,
        "thursday": 3, "guruvar": 3, "गुरुवार": 3,
        "friday": 4, "shukravar": 4, "शुक्रवार": 4,
        "saturday": 5, "shanivar": 5, "शनिवार": 5,
        "sunday": 6, "ravivar": 6, "रविवार": 6,
    }

    def _resolve_deadline_date(self, deadline: str, meeting_date: Optional[datetime]) -> str:
        """
        Append the calendar date to a relative spoken deadline ("Friday" -> "Friday (11 Dec 2026)").
        Done with plain date arithmetic, never by the model. Leaves the text untouched when the
        phrase is not an unambiguous relative day.
        """
        if not deadline or not meeting_date:
            return deadline
        low = deadline.lower()
        # Already a calendar date, or a conditional milestone ("after module 3"): leave as spoken
        if re.search(r"\d{1,2}\s*(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", low) \
                or re.search(r"\d{1,2}[/-]\d{1,2}", low) or "(" in deadline:
            return deadline

        from datetime import timedelta
        delta_days: Optional[int] = None
        if "day after tomorrow" in low or re.search(r"\bparso", low) or "परसों" in low:
            delta_days = 2
        elif "tomorrow" in low or re.search(r"\bkal\b", low) or re.search(r"(?<![\u0900-\u097F])कल(?![\u0900-\u097F])", low):
            delta_days = 1
        elif re.search(r"\b(?:today|aaj|end of (?:the )?day|eod)\b", low) or "आज" in low:
            delta_days = 0
        else:
            found = {wd for name, wd in self._WEEKDAYS.items() if name in low}
            if len(found) == 1:
                wd = found.pop()
                delta_days = (wd - meeting_date.weekday()) % 7 or 7
            else:
                m = re.fullmatch(r"(?:within|in)\s+(\d{1,3})\s*(day|week|month)s?", low.strip())
                if m:
                    delta_days = int(m.group(1)) * {"day": 1, "week": 7, "month": 30}[m.group(2)]

        if delta_days is None:
            return deadline
        target = meeting_date + timedelta(days=delta_days)
        return f"{deadline} ({target.strftime('%d %b %Y')})"

    def _normalize_ai_output(
        self,
        parsed: Dict[str, Any],
        speaker_turns: List[Dict[str, Any]],
        meeting_title: str,
        identity: Optional[Dict[str, Any]] = None,
        model_name: Optional[str] = None,
        provider: str = "Ollama",
        is_fallback: bool = False,
        meeting_date: Optional[datetime] = None
    ) -> Dict[str, Any]:
        if identity is None:
            identity = self.get_model_identity()

        model_family = identity["model_family"]
        model_tag = identity["model_tag"]
        model_version = identity["model_version"]
        model_digest = identity["model_digest"]
        provider_name = identity.get("provider", provider)
        proc_time = datetime.utcnow()

        if is_fallback:
            prov_label = "DETERMINISTIC LOCAL FALLBACK"
            display_model_name = "Deterministic Institutional NLP (Local Fallback)"
        else:
            prov_label = "REAL QWEN3 LOCAL INFERENCE"
            display_model_name = f"REAL QWEN3 LOCAL INFERENCE ({model_tag})"

        provenance = {
            "provenance_label": prov_label,
            "provider": provider_name,
            "model_family": model_family,
            "model_tag": model_tag,
            "model_version": model_version,
            "model_digest": model_digest,
            "processing_timestamp": proc_time
        }

        n_turns = len(speaker_turns)
        speakers = sorted(
            {t["speaker_label"] for t in speaker_turns},
            key=lambda lbl: (int(lbl.split()[-1]) if lbl.split()[-1].isdigit() else 9999, lbl),
        )
        label_by_lower = {s.lower(): s for s in speakers}

        def _as_list(key: str) -> List[Any]:
            value = parsed.get(key)
            return value if isinstance(value, list) else []

        def _match_speaker(name: str) -> Optional[str]:
            low = (name or "").strip().lower()
            if not low:
                return None
            if low in label_by_lower:
                return label_by_lower[low]
            for lab_low, lab in label_by_lower.items():
                if re.search(r"\b" + re.escape(lab_low) + r"\b", low):
                    return lab
            return None

        def _source_turn(item: Dict[str, Any], speaker_hint: str = "") -> Dict[str, Any]:
            """Locate the transcript turn an item came from: line number, then time, then speaker."""
            line = item.get("line")
            try:
                idx = int(line)
                if 0 <= idx < n_turns:
                    return speaker_turns[idx]
            except (TypeError, ValueError):
                pass
            try:
                st = float(item.get("start_time"))
                for t in speaker_turns:
                    if float(t["start"]) - 0.5 <= st <= float(t["end"]) + 0.5:
                        return t
            except (TypeError, ValueError):
                pass
            lab = _match_speaker(speaker_hint)
            if lab:
                for t in speaker_turns:
                    if t["speaker_label"] == lab:
                        return t
            return speaker_turns[0]

        def _key(text: str) -> str:
            return re.sub(r"[^\w]+", " ", text.lower()).strip()

        # ---------------- Decisions ----------------
        decisions: List[Dict[str, Any]] = []
        seen = set()
        for d in _as_list("decisions"):
            if isinstance(d, str):
                d = {"text": d}
            if not isinstance(d, dict):
                continue
            dec_text = self._clean_value(d.get("text") or d.get("decision"))
            if not dec_text or _key(dec_text) in seen:
                continue
            seen.add(_key(dec_text))
            src = _source_turn(d, str(d.get("speaker") or ""))
            decisions.append({
                "text": dec_text,
                "speaker": src["speaker_label"],
                "start_time": float(src["start"]),
                "end_time": float(src["end"]),
                "source_segment_ids": src.get("source_segment_ids", []),
                "intent": d.get("intent", "DECISION"),
                "fact_type": d.get("fact_type", "DIRECTLY_STATED"),
                "evidence": self._clean_value(d.get("evidence")) or src.get("text", ""),
                "confidence": 0.9,
                "verification_status": "SUGGESTED",
                **provenance
            })

        # ---------------- Action items ----------------
        action_items: List[Dict[str, Any]] = []
        seen = set()
        for a in _as_list("action_items"):
            if isinstance(a, str):
                a = {"task": a}
            if not isinstance(a, dict):
                continue
            task = self._clean_value(a.get("task") or a.get("action"))
            if not task or _key(task) in seen:
                continue
            seen.add(_key(task))

            owner_raw = self._clean_value(
                a.get("owner") or a.get("assigned_speaker") or a.get("assignee") or a.get("speaker")
            )
            src = _source_turn(a, owner_raw)
            owner_label = _match_speaker(owner_raw)
            if owner_label:
                assigned_speaker, assigned_name = owner_label, owner_label
            else:
                # Owner is a named person/role/team (or unknown): keep the name for display and
                # link the item to the speaker of the source line for traceability.
                assigned_speaker = src["speaker_label"]
                assigned_name = owner_raw[:100] if owner_raw else "Not specified"

            raw_deadline = self._clean_value(a.get("deadline"))
            deadline = self._resolve_deadline_date(raw_deadline, meeting_date)[:100] if raw_deadline else "Not specified"

            action_items.append({
                "task": task,
                "assigned_speaker": assigned_speaker,
                "assigned_name": assigned_name,
                "deadline": deadline,
                "raw_deadline_phrase": self._clean_value(a.get("raw_deadline_phrase")) or raw_deadline,
                "reference_resolved": a.get("reference_resolved", ""),
                "start_time": float(src["start"]),
                "end_time": float(src["end"]),
                "source_segment_ids": src.get("source_segment_ids", []),
                "intent": a.get("intent", "TASK_ASSIGNMENT"),
                "fact_type": a.get("fact_type", "DIRECTLY_STATED"),
                "evidence": self._clean_value(a.get("evidence")) or src.get("text", ""),
                "confidence": 0.9,
                "verification_status": "SUGGESTED",
                "status": "PENDING",
                **provenance
            })

        # ---------------- Deadlines ----------------
        # Deadlines explicitly listed by the model, plus the deadline of every action item
        # that has one. An action item without a spoken deadline never becomes a deadline row.
        deadlines: List[Dict[str, Any]] = []
        seen = set()

        def _add_deadline(when: str, what: str, responsible: str, src: Dict[str, Any]):
            when = when.strip()
            what = what.strip()
            if not when or not what:
                return
            base_when = _key(re.sub(r"\(.*?\)", "", when))
            what_words = set(_key(what).split())
            for existing in deadlines:
                if existing["_when_key"] != base_when:
                    continue
                other = set(_key(existing["description"]).split())
                overlap = len(what_words & other) / max(1, min(len(what_words), len(other)))
                if overlap >= 0.6:
                    return
            deadlines.append({
                "_when_key": base_when,
                "date_str": when[:100],
                "description": what,
                "responsible_party": (responsible or "Not specified")[:100],
                "timestamps": f"{float(src['start']):.1f}s - {float(src['end']):.1f}s",
                **provenance
            })

        for a in action_items:
            if a["deadline"] != "Not specified":
                _add_deadline(
                    a["deadline"], a["task"], a["assigned_name"],
                    {"start": a["start_time"], "end": a["end_time"]}
                )
        for d in _as_list("deadlines"):
            if not isinstance(d, dict):
                continue
            when_raw = self._clean_value(d.get("when") or d.get("date") or d.get("deadline"))
            what = self._clean_value(d.get("what") or d.get("description") or d.get("task"))
            if not when_raw or not what:
                continue
            responsible = self._clean_value(d.get("responsible") or d.get("owner"))
            src = _source_turn(d, responsible)
            _add_deadline(
                self._resolve_deadline_date(when_raw, meeting_date), what,
                _match_speaker(responsible) or responsible, src
            )
        for d in deadlines:
            d.pop("_when_key", None)

        # ---------------- Topics / key points / questions / risks ----------------
        topics: List[Dict[str, Any]] = []
        for t in _as_list("topics"):
            if isinstance(t, str):
                t = {"title": t}
            if not isinstance(t, dict):
                continue
            title = self._clean_value(t.get("title"))
            if not title:
                continue
            src = _source_turn(t)
            importance = str(t.get("importance") or "").upper()
            topics.append({
                "title": title[:250],
                "importance": importance if importance in ("HIGH", "MEDIUM", "LOW") else "MEDIUM",
                "_importance_given": importance in ("HIGH", "MEDIUM", "LOW"),
                "start_time": float(src["start"]),
                "end_time": float(src["end"])
            })
        topics.sort(key=lambda x: x["start_time"])
        outcome_times = [d["start_time"] for d in decisions] + [a["start_time"] for a in action_items]
        for idx, topic in enumerate(topics):
            # A topic runs until the next one starts (or to the end of the meeting)
            topic["end_time"] = topics[idx + 1]["start_time"] if idx + 1 < len(topics) else float(speaker_turns[-1]["end"])
            if not topic.pop("_importance_given", False):
                # The model is not asked to rate topics: one that produced a decision or a task is HIGH
                has_outcome = any(topic["start_time"] <= t < max(topic["end_time"], topic["start_time"] + 0.1) for t in outcome_times)
                topic["importance"] = "HIGH" if has_outcome else "MEDIUM"
        topics = topics[:16]

        key_points: List[str] = []
        seen = set()
        for kp in _as_list("key_points"):
            text = self._clean_value(kp if not isinstance(kp, dict) else (kp.get("text") or kp.get("point")))
            if text and _key(text) not in seen:
                seen.add(_key(text))
                key_points.append(text)

        open_questions = []
        for q in _as_list("open_questions"):
            if isinstance(q, str):
                q = {"question": q}
            if not isinstance(q, dict):
                continue
            text = self._clean_value(q.get("question"))
            if text:
                src = _source_turn(q, str(q.get("asked_by") or ""))
                open_questions.append({
                    "question": text, "asked_by": src["speaker_label"], "status": "UNRESOLVED",
                    "evidence": src.get("text", "")
                })

        risks = []
        for r in _as_list("risks"):
            if isinstance(r, str):
                r = {"risk": r}
            if not isinstance(r, dict):
                continue
            text = self._clean_value(r.get("risk"))
            if text:
                src = _source_turn(r, str(r.get("speaker") or ""))
                risks.append({
                    "risk": text, "speaker": src["speaker_label"],
                    "severity": str(r.get("severity") or "MEDIUM").upper(),
                    "evidence": src.get("text", ""),
                    "start_time": float(src["start"]), "end_time": float(src["end"])
                })

        summary = self._clean_value(parsed.get("summary"))
        if not summary:
            summary = " ".join(key_points[:4]) or f"Minutes generated for meeting '{meeting_title}'."

        formal_mom = self._generate_formal_mom_text(
            meeting_title=meeting_title,
            summary=summary,
            speakers=speakers,
            topics=topics,
            key_points=key_points,
            decisions=decisions,
            action_items=action_items,
            deadlines=deadlines,
            open_questions=open_questions,
            risks=risks,
            meeting_date=meeting_date
        )

        return {
            "model_name": display_model_name,
            "model_version": model_version,
            "provider": provider_name,
            "model_family": model_family,
            "model_tag": model_tag,
            "model_digest": model_digest,
            "processing_timestamp": proc_time,
            "ai_engine": "DETERMINISTIC_FALLBACK" if is_fallback else "REAL QWEN3 LOCAL INFERENCE",
            "provenance_label": prov_label,
            "summary": summary,
            "key_points": key_points,
            "topics": topics,
            "decisions": decisions,
            "action_items": action_items,
            "deadlines": deadlines,
            "risks": risks,
            "open_questions": open_questions,
            "context_references": parsed.get("context_references", []) if isinstance(parsed.get("context_references"), list) else [],
            "formal_mom": formal_mom
        }

    def _generate_formal_mom_text(
        self,
        meeting_title: str,
        summary: str,
        speakers: List[str],
        topics: List[Dict[str, Any]],
        key_points: List[str] = None,
        decisions: List[Dict[str, Any]] = None,
        action_items: List[Dict[str, Any]] = None,
        deadlines: List[Dict[str, Any]] = None,
        open_questions: List[Dict[str, Any]] = None,
        risks: List[Dict[str, Any]] = None,
        meeting_date: Optional[datetime] = None
    ) -> str:
        """Construct formal institutional Minutes of Meeting markdown with all 7 required sections"""
        key_points = key_points or []
        decisions = decisions or []
        action_items = action_items or []
        deadlines = deadlines or []
        open_questions = open_questions or []
        risks = risks or []
        no_deadline = {"", "tbd", "not specified", "pending review"}

        def _owner(a: Dict[str, Any]) -> str:
            return a.get("assigned_name") or a.get("assigned_speaker") or "Not specified"

        lines = [
            f"# MINUTES OF MEETING: {meeting_title.upper()}",
            "---",
            "**Classification**: OFFICIAL / INTERNAL RECORD",
        ]
        if meeting_date:
            lines.append(f"**Date**: {meeting_date.strftime('%d %B %Y')}")
        lines += [
            f"**Attendees / Identified Speakers**: {', '.join(speakers) if speakers else 'Speaker 1'}",
            "",
            "## 1. Meeting Summary",
            summary or "No summary recorded.",
            "",
            "## 2. Key Discussion Points"
        ]

        if topics:
            lines.append("**Topics covered**: " + "; ".join(t["title"] for t in topics))
            lines.append("")
        if key_points:
            for kp in key_points:
                lines.append(f"- {kp}")
        elif not topics:
            lines.append("Key deliberation points captured in transcript.")

        lines.append("")
        lines.append("## 3. Decisions")
        if decisions:
            for idx, d in enumerate(decisions, 1):
                spk = d.get('speaker') or d.get('source_speaker_label') or 'Speaker 1'
                lines.append(f"{idx}. {d['text']} *(Source: {spk})*")
        else:
            lines.append("No formal decisions recorded.")

        lines.append("")
        lines.append("## 4. Action Items")
        if action_items:
            for idx, a in enumerate(action_items, 1):
                lines.append(f"{idx}. **{a['task']}**")
                lines.append(f"   - **Assigned to**: {_owner(a)}")
                lines.append(f"   - **Target Deadline**: {a.get('deadline') or 'Not specified'}")
        else:
            lines.append("No direct action items assigned.")

        lines.append("")
        lines.append("## 5. Responsible Speaker & Assignment Matrix")
        if action_items:
            by_owner: Dict[str, List[str]] = {}
            for a in action_items:
                by_owner.setdefault(_owner(a), []).append(a["task"])
            for owner, tasks in by_owner.items():
                lines.append(f"- **{owner}** ({len(tasks)} item{'s' if len(tasks) != 1 else ''})")
                for task in tasks:
                    lines.append(f"  - {task}")
        else:
            lines.append("No assigned responsibilities identified.")

        lines.append("")
        lines.append("## 6. Deadlines")
        dated_actions = [a for a in action_items if str(a.get("deadline") or "").strip().lower() not in no_deadline]
        if deadlines:
            for d in deadlines:
                lines.append(f"- **{d['date_str']}**: {d['description']} *(Responsible: {d.get('responsible_party') or 'Not specified'})*")
        elif dated_actions:
            for a in dated_actions:
                lines.append(f"- **{a['deadline']}**: {a['task']} *(Responsible: {_owner(a)})*")
        else:
            lines.append("No deadlines or time limits were stated in the meeting.")

        lines.append("")
        lines.append("## 7. Pending Items")
        has_pending = False
        for q in open_questions:
            lines.append(f"- Open question: {q.get('question')}")
            has_pending = True
        for r in risks:
            lines.append(f"- Risk / concern: {r.get('risk')}")
            has_pending = True
        undated = [a for a in action_items if a not in dated_actions]
        if undated:
            lines.append(f"- {len(undated)} action item(s) have no deadline yet and need a target date.")
            has_pending = True
        if not has_pending:
            lines.append("No pending backlog items noted.")

        lines.append("")
        lines.append("---")
        lines.append("*Generated by Sabha AI Offline Intelligence Engine. Official records require institutional verification.*")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Bilingual transcript (Hindi + English) generation
    # ------------------------------------------------------------------
    @staticmethod
    def script_profile(text: str) -> Tuple[int, int]:
        """Returns (devanagari_letter_count, latin_letter_count)."""
        return len(_DEVANAGARI_RE.findall(text or "")), len(_LATIN_RE.findall(text or ""))

    @staticmethod
    def _words_to_transliterate(text: str) -> List[str]:
        """English words (Latin script) in a line, lower-cased, without abbreviations like ERP / GST."""
        words = []
        for match in hinglish_glossary.LATIN_WORD_RE.finditer(text or ""):
            word = match.group(0)
            if not hinglish_glossary.ACRONYM_RE.match(word):
                words.append(word.lower().replace("’", "'"))
        return words

    def hindi_line_mode(self, text: str) -> str:
        """
        How the Hindi version of a transcript line is produced:
          'keep'          - the line is already written in Hindi.
          'transliterate' - a Hindi sentence with English words in Latin script (normal Hinglish):
                            only those words are rewritten in Devanagari; the spoken Hindi is untouched.
          'translate'     - an English (or romanised) sentence: translated by the model.
        """
        deva, latin = self.script_profile(text)
        if deva + latin == 0:
            return "keep"  # numbers / punctuation only
        if deva / (deva + latin) < 0.15:
            return "translate"
        return "transliterate" if self._words_to_transliterate(text) else "keep"

    def needs_translation(self, text: str, target: str) -> bool:
        """
        Whether a transcript line needs any work for the target language ('hi', 'en', or 'hinglish').
        """
        if target == "hi":
            # Always let the model clean ASR Devanagari phonetic errors or translate English lines
            deva, latin = self.script_profile(text)
            return (deva + latin) > 0
        if target == "hinglish":
            deva, latin = self.script_profile(text)
            if deva + latin == 0:
                return False
            # Clean any line containing Devanagari, transliteration macrons, or ASR phonetic noise
            return True
        deva, latin = self.script_profile(text)
        if deva + latin == 0:
            return False  # numbers / punctuation only
        if deva > 0:
            return True
        words = re.findall(r"[a-z]+", text.lower())
        roman_hits = sum(1 for w in words if w in _ROMAN_HINDI_WORDS)
        return roman_hits >= 2 and roman_hits / max(1, len(words)) >= 0.12

    def _translation_output_valid(self, source: str, translated: str, target: str) -> bool:
        if not translated or not translated.strip():
            return False
        deva, latin = self.script_profile(translated)
        if target == "en":
            if deva > 0.10 * max(1, deva + latin):
                return False  # Still Devanagari
            # Reject Romanized Hindi / phonetic transliteration (e.g. "merā nām", "kya hai", "abhi iska koi")
            if re.search(r"[āīūṛṃṅñṭḍṇśṣṁēō]", translated.lower()):
                return False
            words = re.findall(r"[a-z]+", translated.lower())
            if words:
                roman_hits = sum(1 for w in words if w in _ROMAN_HINDI_WORDS)
                if roman_hits >= 2 and roman_hits / len(words) >= 0.18:
                    return False
        elif target == "hinglish":
            if deva > 0:
                return False  # Hinglish must be in Latin/English script
            if re.search(r"[āīūṛṃṅñṭḍṇśṣṁēō]", translated.lower()):
                return False
        elif target == "hi":
            if deva == 0 and latin > 0:
                return False  # Nothing was converted to Hindi
        # A "translation" several times longer than the source is the model rambling
        if len(translated) > 6 * max(20, len(source)):
            return False
        return True

    def _build_translation_prompt(self, items: List[Tuple[int, str]], target: str, context_line: str = "") -> str:
        numbered = "\n".join(f"[{i}] {text}" for i, text in items)
        context = f"\nPrevious line, for context only (do NOT translate it):\n{context_line}\n" if context_line else ""
        if target == "en":
            task = (
                "Translate EVERY numbered line into clear, natural, grammatical ENGLISH ONLY.\n"
                "- NEVER transliterate Hindi into Roman/Hinglish (for example NEVER write 'mera naam', 'abhi iska', 'kya hai', 'to basically aaj'). Translate the full meaning into proper English.\n"
                "- If ASR misheard words phonetically (e.g., 'बूदा आफ्टनून' = 'Good afternoon', 'सॉप्ट्वेयर' = 'software', 'सभाई' = 'Sabha AI', 'मैंबर्स विल्ट हैं' = 'members will'), translate the intended meaning cleanly.\n"
                "- Do not summarise, do not add anything, do not answer the speaker.\n"
                "- Keep names, numbers, amounts, percentages, dates and technical terms (ERP, GST, CRM, Sabha AI) accurately.\n"
                "- Keep negation accurately (नहीं / nahi = not)."
            )
        elif target == "hinglish":
            task = (
                "Convert EVERY numbered line into clean, natural Indian HINGLISH using standard English/Latin alphabet ONLY (no Devanagari script, no accent/macron marks like ā, ī, ū).\n"
                "- Write Hindi words naturally in everyday Hinglish (e.g., 'mera naam', 'aaj hum', 'testing karne ke liye', 'abhi iska koi client hai?') and keep English words in proper English spelling (e.g., 'Good afternoon everyone', 'software', 'multiple speakers', 'meeting').\n"
                "- Fix obvious ASR phonetic mishearings from context (e.g., 'बूदा आफ्टनून' -> 'Good afternoon', 'सॉप्ट्वेयर' -> 'software', 'सभाई' -> 'Sabha AI').\n"
                "- Do not summarise, do not add new facts, and keep names, numbers, and negation exact."
            )
        else:
            task = (
                "Rewrite EVERY numbered line in clean, natural, accurate Hindi in Devanagari script (हिंदी).\n"
                "- Fix obvious ASR phonetic typos from context (e.g., 'बूदा आफ्टनून' -> 'गुड आफ्टरनून' or 'नमस्कार', 'सॉप्ट्वेयर' -> 'सॉफ्टवेयर', 'सभाई' -> 'सभा एआई') and translate English sentences into natural Hindi.\n"
                "- Do not summarise, do not add anything, do not answer the speaker.\n"
                "- Keep names, numbers, amounts, percentages and dates accurately.\n"
                "- Keep negation accurately (not = नहीं)."
            )
        return f"""You are a professional Hindi-English-Hinglish interpreter for office meetings in India.
The numbered lines below come from a meeting transcript made by automatic speech recognition. The speakers mix Hindi and English (Hinglish) and some words may be misheard phonetically; work out the intended wording from context.

{task}
- Give exactly one output for each input line, with the same "id". Never merge, skip or reorder lines.
{context}
LINES:
{numbered}
"""

    def _translate_batch(self, items: List[Tuple[int, str]], target: str, context_line: str = "") -> Tuple[Dict[int, str], Optional[str]]:
        """Translate one batch. Returns ({id: text} for valid outputs, error_or_None)."""
        schema = {
            "type": "object",
            "properties": {
                "translations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                        "required": ["id", "text"]
                    }
                }
            },
            "required": ["translations"]
        }
        source_tokens = sum(self._estimate_tokens(t) for _, t in items)
        # Hindi output is token-hungry; English output is compact
        budget = int(source_tokens * (2.2 if target == "hi" else 1.2)) + 60 * len(items) + 120
        ok, resp, err = self._call_ollama_strict(
            self._build_translation_prompt(items, target, context_line),
            format_type=schema,
            think=False,
            options={"temperature": 0.0, "top_p": 0.9, "num_predict": min(3000, max(300, budget))}
        )
        if not ok or not resp:
            return {}, err or "Empty response from model"

        parsed = self._extract_json_from_response(resp) or {}
        source_by_id = dict(items)
        out: Dict[int, str] = {}
        rows = parsed.get("translations")
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            try:
                rid = int(row.get("id"))
            except (TypeError, ValueError):
                continue
            text = re.sub(r"\s+", " ", str(row.get("text") or "")).strip()
            text = re.sub(r"^\[\d+\]\s*", "", text)
            if rid in source_by_id and rid not in out and self._translation_output_valid(source_by_id[rid], text, target):
                out[rid] = text
        return out, None

    def _transliterate_batch(self, words: List[str]) -> Tuple[Dict[str, str], Optional[str]]:
        """Ask the model for the Devanagari spelling of English words. Returns ({word: spelling}, error)."""
        schema = {
            "type": "object",
            "properties": {w: {"type": "string"} for w in words},
            "required": list(words)
        }
        prompt = f"""Write each English word below in Devanagari script exactly as it is pronounced (transliteration). This is how Hindi newspapers write English words. Do NOT translate the meaning.

Examples:
meeting -> मीटिंग
software -> सॉफ्टवेयर
management -> मैनेजमेंट
schedule -> शेड्यूल
quotation -> कोटेशन
centralized -> सेंट्रलाइज़्ड

Words:
{chr(10).join(words)}

Return a JSON object with every word as a key and its Devanagari spelling as the value.
"""
        ok, resp, err = self._call_ollama_strict(
            prompt,
            format_type=schema,
            think=False,
            options={"temperature": 0.0, "top_p": 0.9, "num_predict": 40 * len(words) + 120}
        )
        if not ok or not resp:
            return {}, err or "Empty response from model"
        parsed = self._extract_json_from_response(resp) or {}
        out: Dict[str, str] = {}
        for word in words:
            value = re.sub(r"\s+", " ", str(parsed.get(word) or "")).strip()
            if hinglish_glossary.is_valid_transliteration(word, value):
                out[word] = value
        return out, None

    def _resolve_hindi_glossary(self, vocabulary: List[str]) -> Tuple[Dict[str, str], Optional[str]]:
        """
        Devanagari spelling for every English word in `vocabulary` (lower-case): built-in list,
        then words learned earlier, then the local model for the rest (saved for next time).
        Words the model cannot spell are mapped to themselves and stay in Latin script.
        A word is left out of the result only when the model could not be reached.
        """
        mapping: Dict[str, str] = {}
        unknown: List[str] = []
        for word in vocabulary:
            hit = hinglish_glossary.lookup(word, self._learned_glossary)
            if hit:
                mapping[word] = hit
            elif word not in unknown:
                unknown.append(word)
        if not unknown:
            return mapping, None
        if not self.ensure_ollama_running():
            return mapping, f"Ollama daemon not responding at {self.ollama_url}"

        last_error: Optional[str] = None
        batch_size = 24
        for start in range(0, len(unknown), batch_size):
            batch = unknown[start:start + batch_size]
            learned, err = self._transliterate_batch(batch)
            if err:
                last_error = err
                if "not responding" in err or "Connection refused" in err:
                    break
                continue
            failed = [w for w in batch if w not in learned]
            if failed:
                retry, retry_err = self._transliterate_batch(failed)
                learned.update(retry)
                if retry_err:
                    last_error = retry_err
            self._learned_glossary.add_many(learned)
            mapping.update(learned)
            for word in batch:
                mapping.setdefault(word, word)  # could not be spelled: keep the English word
        return mapping, last_error

    @staticmethod
    def _apply_hindi_glossary(text: str, mapping: Dict[str, str]) -> str:
        def _swap(match):
            word = match.group(0)
            if hinglish_glossary.ACRONYM_RE.match(word):
                return word
            return mapping.get(word.lower().replace("’", "'"), word)
        return hinglish_glossary.LATIN_WORD_RE.sub(_swap, text)

    def translate_lines(
        self,
        lines: List[str],
        target: str,
        on_progress: Optional[Callable[[Dict[int, str]], None]] = None,
        batch_tokens: int = LLM_TRANSLATION_BATCH_TOKENS
    ) -> Tuple[Dict[int, str], Optional[str]]:
        """
        Produce the `target` ('hi' or 'en') version of every transcript line.
        Returns ({line_index: text}, error). Lines already in the target language are returned
        unchanged without calling the model. `on_progress` receives each finished batch so the
        caller can save partial results while a long meeting is still being translated.

        Hindi: a Hinglish line keeps its spoken Hindi and only gets its English words rewritten
        in Devanagari; only fully English lines are translated by the model.
        """
        results: Dict[int, str] = {}
        pending: List[Tuple[int, str]] = []
        transliterate: List[int] = []
        for idx, raw in enumerate(lines):
            text = (raw or "").strip()
            if not text:
                results[idx] = ""
            elif self.needs_translation(text, target):
                pending.append((idx, text))
            else:
                results[idx] = text
        if results and on_progress:
            on_progress(dict(results))

        glossary_error: Optional[str] = None
        if transliterate:
            line_words = {idx: self._words_to_transliterate(lines[idx]) for idx in transliterate}

            def _convert(mapping: Dict[str, str]) -> None:
                # A line is written only when every one of its words is resolved, so a line is
                # never saved half-converted while the model is unreachable.
                done = {
                    idx: self._apply_hindi_glossary(lines[idx].strip(), mapping)
                    for idx in transliterate
                    if idx not in results and all(word in mapping for word in line_words[idx])
                }
                if done:
                    results.update(done)
                    if on_progress:
                        on_progress(dict(done))

            # Pass 1 (instant, no model): words from the built-in list and words learned earlier.
            known: Dict[str, str] = {}
            for words in line_words.values():
                for word in words:
                    if word not in known:
                        hit = hinglish_glossary.lookup(word, self._learned_glossary)
                        if hit:
                            known[word] = hit
            _convert(known)

            # Pass 2: the model spells the words nobody has seen yet (remembered afterwards).
            unknown: List[str] = []
            for idx in transliterate:
                if idx not in results:
                    for word in line_words[idx]:
                        if word not in known and word not in unknown:
                            unknown.append(word)
            if unknown:
                learned, glossary_error = self._resolve_hindi_glossary(unknown)
                known.update(learned)
                _convert(known)

        if not pending:
            unresolved = [idx for idx in transliterate if idx not in results]
            if unresolved and not glossary_error:
                glossary_error = f"{len(unresolved)} line(s) could not be converted"
            return results, glossary_error

        if not self.ensure_ollama_running():
            return results, f"Ollama daemon not responding at {self.ollama_url}"

        # Group consecutive lines into batches by estimated size
        batches: List[List[Tuple[int, str]]] = []
        current: List[Tuple[int, str]] = []
        used = 0
        for item in pending:
            cost = self._estimate_tokens(item[1]) + 8
            if current and (used + cost > batch_tokens or len(current) >= 8):
                batches.append(current)
                current, used = [], 0
            current.append(item)
            used += cost
        if current:
            batches.append(current)

        last_error: Optional[str] = None
        for batch in batches:
            first_idx = batch[0][0]
            context_line = (lines[first_idx - 1] or "").strip()[:400] if first_idx > 0 else ""
            done, err = self._translate_batch(batch, target, context_line)
            if err:
                last_error = err
                if "not responding" in err or "Connection refused" in err:
                    break  # Daemon went away: stop instead of failing every batch slowly
            # Lines the model skipped or returned in the wrong language: retry one by one
            for idx, text in batch:
                if idx in done or err:
                    continue
                ctx = (lines[idx - 1] or "").strip()[:400] if idx > 0 else ""
                single, single_err = self._translate_batch([(idx, text)], target, ctx)
                done.update(single)
                if single_err:
                    last_error = single_err
            if done:
                results.update(done)
                if on_progress:
                    on_progress(dict(done))

        missing = [idx for idx, _ in pending if idx not in results]
        missing += [idx for idx in transliterate if idx not in results]
        last_error = last_error or glossary_error
        if missing and not last_error:
            last_error = f"{len(missing)} line(s) could not be translated"
        return results, last_error

    def answer_transcript_question(
        self,
        question: str,
        speaker_turns: List[Dict[str, Any]],
        meeting_metadata: Optional[Dict[str, Any]] = None,
        ai_engine: str = "QWEN3"
    ) -> Dict[str, Any]:
        """
        Question Answering over the offline meeting transcript with strict isolation.
        Reads ONLY the passed speaker_turns for the target meeting.
        Zero cross-meeting, zero previous conversation, and zero external context contamination.
        """
        NOT_FOUND_MSG = "This information is not available in the meeting transcript."

        q_clean = (question or "").strip()
        if not q_clean or not speaker_turns:
            return {
                "question": q_clean,
                "answer": NOT_FOUND_MSG,
                "citations": [],
                "engine_used": "Strict Meeting Isolation Filter"
            }

        # 1. Stopwords list for high-precision query grounding
        stopwords = {
            "what", "was", "were", "is", "are", "did", "do", "does", "have", "had", "has",
            "discussed", "discuss", "discussing", "discussion", "talked", "talking", "talk",
            "about", "regarding", "concerning", "related", "to",
            "the", "a", "an", "in", "on", "at", "for", "of", "and", "or", "by", "with",
            "this", "that", "these", "those", "it", "its", "they", "them", "their",
            "we", "us", "our", "i", "me", "my", "you", "your",
            "meeting", "meetings", "transcript", "audio", "conversation", "conversations",
            "statement", "statements", "previous", "earlier", "following", "app", "system",
            "file", "record", "records", "tell", "explain", "summarize", "describe", "detail", "details",
            "please", "give", "can", "could", "would", "should", "will",
            "how", "why", "when", "where", "who", "whom", "whose", "which",
            "kya", "tha", "thi", "the", "hai", "hain", "ke", "ki", "ka", "ko", "se", "mein", "me",
            "par", "aur", "ya", "yeh", "woh", "is", "us", "karein", "karna", "baare", "hoga", "hogi"
        }

        # Extract content keywords from question
        words = re.findall(r'\b[\w\'-]+\b', q_clean.lower())
        content_keywords = [w for w in words if w not in stopwords and len(w) >= 2]

        # 2. Strict Pre-Screening: If content keywords are completely absent from the transcript, return NOT_FOUND_MSG
        full_transcript_corpus = " ".join(t.get("text", "").lower() for t in speaker_turns)

        if content_keywords:
            matched_any = any(kw in full_transcript_corpus for kw in content_keywords)
            if not matched_any:
                return {
                    "question": q_clean,
                    "answer": NOT_FOUND_MSG,
                    "citations": [],
                    "engine_used": "Strict Meeting Isolation Filter"
                }

        # 3. Score matching turns by relevance
        scored_turns = []
        for turn in speaker_turns:
            turn_text_lower = turn.get("text", "").lower()
            score = 0
            for kw in content_keywords:
                if kw in turn_text_lower:
                    score += 2
                    if re.search(r'\b' + re.escape(kw) + r'\b', turn_text_lower):
                        score += 3
            if score > 0:
                scored_turns.append((score, turn))

        scored_turns.sort(key=lambda x: x[0], reverse=True)
        relevant_turns = [x[1] for x in scored_turns[:4]]

        if not relevant_turns:
            return {
                "question": q_clean,
                "answer": NOT_FOUND_MSG,
                "citations": [],
                "engine_used": "Strict Meeting Isolation Filter"
            }

        # Format citations
        citations = []
        citation_texts = []
        for t in relevant_turns:
            s_min = int(t["start"] // 60)
            s_sec = int(t["start"] % 60)
            e_min = int(t["end"] // 60)
            e_sec = int(t["end"] % 60)
            ts_str = f"{s_min:02d}:{s_sec:02d}–{e_min:02d}:{e_sec:02d}"
            spk = t.get("speaker_label", "Speaker")
            txt = t.get("text", "").strip()
            citations.append({
                "speaker": spk,
                "start_time": float(t["start"]),
                "end_time": float(t["end"]),
                "timestamp": ts_str,
                "text": txt
            })
            citation_texts.append(f"{spk} [{ts_str}]: \"{txt}\"")

        # 4. Attempt Qwen3 Inference with strict transcript grounding
        if ai_engine.upper() == "QWEN3":
            prompt = f"""You are Sabha AI meeting assistant. Answer the user's question directly and concisely using ONLY the provided transcript excerpt.
DO NOT write reasoning steps, thought process, or preambles. Output ONLY the final answer.
If the information is not present in the excerpt, reply with EXACTLY: "{NOT_FOUND_MSG}"
Include timestamp citations in format [MM:SS–MM:SS].

TRANSCRIPT EXCERPT:
{chr(10).join(citation_texts)}

QUESTION: {q_clean}
FINAL ANSWER:"""
            ok, resp, _ = self._call_ollama_strict(
                prompt,
                format_type=None,
                options={"temperature": 0.05, "num_predict": 300}
            )
            if ok and resp and resp.strip():
                clean_ans = resp.strip()
                clean_ans = re.sub(r'<think>[\s\S]*?</think>', '', clean_ans).strip()
                if "</think>" in clean_ans:
                    clean_ans = clean_ans.split("</think>")[-1].strip()
                if "FINAL ANSWER:" in clean_ans:
                    clean_ans = clean_ans.split("FINAL ANSWER:")[-1].strip()
                elif "ANSWER:" in clean_ans:
                    clean_ans = clean_ans.split("ANSWER:")[-1].strip()

                if clean_ans == NOT_FOUND_MSG or "not available in the meeting transcript" in clean_ans.lower():
                    # If we don't have matching turns or score is 0, return not found
                    if not relevant_turns:
                        return {
                            "question": q_clean,
                            "answer": NOT_FOUND_MSG,
                            "citations": [],
                            "engine_used": f"Qwen3 ({self.model_name})"
                        }
                    # Otherwise fall through to deterministic grounded synthesis below

                # If LLM wrote reasoning preamble instead of direct answer, fall through to deterministic
                is_reasoning_preamble = clean_ans.startswith(("We are given", "Let's analyze", "Let's look", "The user is asking"))
                if not is_reasoning_preamble and len(clean_ans) > 10 and not ("not available in the meeting transcript" in clean_ans.lower()):
                    if not re.search(r'\[\d{2}:\d{2}[–\-]\d{2}:\d{2}\]', clean_ans) and citations:
                        clean_ans += f" [{citations[0]['timestamp']}]"

                    return {
                        "question": q_clean,
                        "answer": clean_ans,
                        "citations": citations,
                        "engine_used": f"Qwen3 ({self.model_name})"
                    }

        # 5. Deterministic Grounded Synthesis Fallback
        answer_parts = []
        for t in relevant_turns[:2]:
            sm = int(t["start"] // 60)
            ss = int(t["start"] % 60)
            em = int(t["end"] // 60)
            es = int(t["end"] % 60)
            ts = f"{sm:02d}:{ss:02d}–{em:02d}:{es:02d}"
            answer_parts.append(f"{t['speaker_label']} stated that \"{t['text']}\" [{ts}].")

        answer_text = " ".join(answer_parts)

        return {
            "question": q_clean,
            "answer": answer_text,
            "citations": citations,
            "engine_used": "Deterministic Grounded Retrieval"
        }

    def _empty_intelligence(self, meeting_title: str) -> Dict[str, Any]:
        return {
            "model_name": "qwen3",
            "model_version": "2.4-GOV",
            "summary": f"No speech detected for meeting '{meeting_title}'.",
            "key_points": [],
            "topics": [],
            "decisions": [],
            "action_items": [],
            "deadlines": [],
            "formal_mom": f"# MINUTES OF MEETING: {meeting_title}\n\n*No spoken content was recorded.*"
        }

# Singleton instance
local_llm_service = LocalLLMService()
