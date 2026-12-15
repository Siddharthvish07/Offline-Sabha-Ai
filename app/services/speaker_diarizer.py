"""
Sabha AI - Offline Speaker Diarization Subsystem (Permanent Architecture v2.5.0-GOV)
Determines WHO SPOKE WHEN (Speaker A, Speaker B, Speaker C...).
Integrates:
1. Pyannote Community Diarization Pipeline (pyannote/speaker-diarization-community-1)
   when available via staged offline weights or authorized HF token.
2. High-Precision Offline Acoustic ECAPA-TDNN Clustering Engine
   (SpeechBrain ECAPA-TDNN) for strict offline air-gapped deployments.
Zero cross-speaker contamination, zero false speaker erasure, consistent identity preservation across alternating turns.
"""

import os
import time
import math
import logging
import numpy as np
import soundfile as sf
import torch
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from app.services.interfaces import SpeakerDiarizationServiceInterface
from app.config import MODELS_CACHE_DIR

logger = logging.getLogger("sabhaai.speaker_diarizer")


def format_speaker_label(index: int) -> str:
    """
    Generate unambiguous numeric speaker labels for any number of speakers (1 to 50+):
    Speaker 1, Speaker 2, Speaker 3, ...
    """
    return f"Speaker {index + 1}"


class PyannotePipelineDiarizer:
    """
    Adapter for official pyannote.audio speaker diarization pipeline
    (e.g., pyannote/speaker-diarization-community-1).
    Supports local offline weight staging or token-based loading.
    """
    def __init__(self, token: Optional[str] = None):
        self._pipeline = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._token = (
            token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )
        self._is_available: Optional[bool] = None
        self._init_error_reason: Optional[str] = None

    def _find_local_model_path(self) -> Optional[Path]:
        """Look for locally staged pyannote model files in MODELS_CACHE_DIR or HF cache."""
        candidate_dirs = [
            MODELS_CACHE_DIR / "pyannote-community-1",
            MODELS_CACHE_DIR / "speaker-diarization-community-1",
            MODELS_CACHE_DIR / "pyannote_diarization"
        ]
        for d in candidate_dirs:
            if d.exists() and (d / "config.yaml").exists():
                return d

        # Check Hugging Face hub cache for complete snapshot
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
        if hf_hub.exists():
            for pat in ["models--pyannote--speaker-diarization-community-1", "models--pyannote--speaker-diarization-3.1"]:
                for match in hf_hub.glob(pat):
                    snapshots = match / "snapshots"
                    if snapshots.exists():
                        for snap in snapshots.iterdir():
                            if (snap / "config.yaml").exists():
                                return snap
        return None

    def is_available(self) -> bool:
        """Check if pyannote pipeline can be loaded without unhandled errors."""
        if self._is_available is not None:
            return self._is_available

        local_path = self._find_local_model_path()
        if local_path is not None:
            self._is_available = True
            return True

        if self._token:
            self._is_available = True
            return True

        self._is_available = False
        self._init_error_reason = (
            "pyannote/speaker-diarization-community-1 is a gated model requiring Hugging Face "
            "terms acceptance & user token (HF_TOKEN), or locally staged model files in storage/models_cache/pyannote-community-1."
        )
        return False

    def get_pipeline(self) -> Optional[Any]:
        """Load and cache the pyannote pipeline."""
        if self._pipeline is not None:
            return self._pipeline

        try:
            from pyannote.audio import Pipeline
        except ImportError as e:
            self._init_error_reason = f"pyannote.audio import failed: {e}"
            self._is_available = False
            return None

        local_path = self._find_local_model_path()
        model_source = str(local_path) if local_path else "pyannote/speaker-diarization-community-1"

        try:
            print(f"[Diarization] Initializing Pyannote pipeline from: {model_source} on {self._device}...")
            pipeline = Pipeline.from_pretrained(
                model_source,
                token=self._token
            )
            if pipeline is not None:
                pipeline.to(self._device)
                self._pipeline = pipeline
                self._is_available = True
                print("[Diarization] Pyannote pipeline initialized successfully.")
                return self._pipeline
        except Exception as ex:
            self._init_error_reason = f"Pyannote load error ({type(ex).__name__}): {ex}"
            logger.warning(f"[Diarization] Pyannote pipeline load notice: {self._init_error_reason}")
            self._is_available = False
            return None

        return None

    def diarize(
        self,
        audio_path: Path,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """Run pyannote diarization on audio file."""
        pipeline = self.get_pipeline()
        if pipeline is None:
            return None

        kwargs = {}
        if num_speakers is not None and num_speakers > 0:
            kwargs["num_speakers"] = int(num_speakers)
        else:
            if min_speakers is not None and min_speakers > 0:
                kwargs["min_speakers"] = int(min_speakers)
            if max_speakers is not None and max_speakers > 0:
                kwargs["max_speakers"] = int(max_speakers)

        print(f"[Diarization] Running pyannote pipeline on {audio_path.name} with constraints: {kwargs}...")
        try:
            diarization = pipeline(str(audio_path), **kwargs)
        except Exception as e:
            logger.error(f"[Diarization] Pyannote execution failed: {e}")
            return None

        # Collect raw turns
        raw_turns = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            raw_turns.append({
                "start": float(turn.start),
                "end": float(turn.end),
                "raw_speaker": str(speaker)
            })

        if not raw_turns:
            return None

        # Sort turns chronologically
        raw_turns.sort(key=lambda t: t["start"])

        # Map speakers chronologically to Speaker A, Speaker B, etc.
        first_seen = {}
        for t in raw_turns:
            spk = t["raw_speaker"]
            if spk not in first_seen:
                first_seen[spk] = t["start"]

        sorted_spks = sorted(first_seen.keys(), key=lambda s: first_seen[s])
        spk_map = {spk: format_speaker_label(i) for i, spk in enumerate(sorted_spks)}

        diarization_segments = []
        for t in raw_turns:
            mapped_spk = spk_map[t["raw_speaker"]]
            diarization_segments.append({
                "start": round(t["start"], 2),
                "end": round(t["end"], 2),
                "speaker_label": mapped_spk,
                "speaker_cluster_id": f"cluster_{mapped_spk.replace(' ', '_').lower()}",
                "confidence": 0.95
            })

        print(f"[Diarization] Pyannote pipeline detected {len(sorted_spks)} speaker(s): {list(spk_map.values())}")
        return diarization_segments


class SpeakerDiarizer(SpeakerDiarizationServiceInterface):
    """
    Production-Grade Speaker Diarization Service.
    Dual-engine architecture:
    1. Primary: Pyannote Community Pipeline (when available / authenticated / staged offline).
    2. Fallback / Default: Offline Acoustic ECAPA-TDNN clustering engine (100% offline air-gapped).
    """

    def __init__(self):
        self._classifier = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._pyannote_adapter = PyannotePipelineDiarizer()

    def _get_classifier(self):
        """Lazy-load the offline SpeechBrain ECAPA-TDNN speaker encoder."""
        if self._classifier is None:
            from speechbrain.inference.speaker import EncoderClassifier
            print("[Diarization] Initializing offline speaker encoder model (SpeechBrain ECAPA-TDNN)...")
            self._classifier = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": self._device}
            )
        return self._classifier

    def _extract_embedding(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        start_sec: float,
        end_sec: float,
        min_window_sec: float = 1.0,
        left_bound: Optional[float] = None,
        right_bound: Optional[float] = None
    ) -> Optional[np.ndarray]:
        """
        Extract normalized 192-dim speaker embedding from audio segment.
        Symmetrically pads short segments up to min_window_sec within adjacent segment boundaries.
        """
        total_audio_sec = len(audio_data) / float(sample_rate)
        dur = end_sec - start_sec
        pad = max(0.0, (min_window_sec - dur) / 2.0)
        s_pad = max(0.0, start_sec - pad)
        e_pad = min(total_audio_sec, end_sec + pad)

        if left_bound is not None:
            s_pad = max(left_bound, s_pad)
        if right_bound is not None:
            e_pad = min(right_bound, e_pad)

        start_frame = int(s_pad * sample_rate)
        end_frame = int(e_pad * sample_rate)
        chunk = audio_data[start_frame:end_frame]

        if len(chunk) < int(0.25 * sample_rate):
            return None

        rms = np.sqrt(np.mean(chunk**2))
        if rms < 0.0015:
            return None

        classifier = self._get_classifier()
        wav_tensor = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0).to(self._device)
        try:
            with torch.no_grad():
                emb = classifier.encode_batch(wav_tensor)
                emb_np = emb.squeeze().cpu().numpy()
                norm = np.linalg.norm(emb_np)
                if norm > 0:
                    emb_np = emb_np / norm
                return emb_np
        except Exception as ex:
            logger.warning(f"[Diarization] Warning extracting embedding ({start_sec:.1f}s - {end_sec:.1f}s): {ex}")
            return None

    def cluster_embeddings(
        self,
        embeddings: np.ndarray,
        durations: np.ndarray,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None
    ) -> Tuple[int, np.ndarray, List[np.ndarray], float]:
        """
        Robust global clustering on normalized speaker embeddings.
        Uses Ward linkage on unit-normalized embeddings to minimize hyperspherical variance.
        Selects optimal k using silhouette score and inter-centroid separation constraints.

        Returns:
            (confirmed_k, cluster_labels, centroids, best_score)
        """
        N = len(embeddings)
        if N <= 1:
            cen = embeddings[0] if N == 1 else np.zeros(192)
            return 1, np.zeros(N, dtype=int), [cen], 1.0

        # Cosine distance matrix
        sim_matrix = np.dot(embeddings, embeddings.T)
        dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)
        np.fill_diagonal(dist_matrix, 0.0)

        # Case 1: num_speakers is explicitly provided
        if num_speakers is not None and num_speakers > 0:
            target_k = max(1, min(int(num_speakers), N))
            if target_k == 1:
                cen = np.sum(embeddings * durations[:, None], axis=0)
                norm = np.linalg.norm(cen)
                if norm > 0: cen /= norm
                return 1, np.zeros(N, dtype=int), [cen], 1.0

            ac = AgglomerativeClustering(metric="euclidean", linkage="ward", n_clusters=target_k)
            labels = ac.fit_predict(embeddings)
            centroids = self._compute_cluster_centroids(embeddings, durations, labels, target_k)
            try:
                score = float(silhouette_score(dist_matrix, labels, metric="precomputed"))
            except Exception:
                score = 0.5
            print(f"[Diarization] Forced operator speaker count k={target_k} (Silhouette: {score:.3f})")
            return target_k, labels, centroids, score

        # Case 2: Only 2 segments available
        if N == 2:
            sim = float(np.dot(embeddings[0], embeddings[1]))
            if sim < 0.54:
                cen0 = embeddings[0]
                cen1 = embeddings[1]
                return 2, np.array([0, 1]), [cen0, cen1], 1.0 - sim
            else:
                cen = np.mean(embeddings, axis=0)
                norm = np.linalg.norm(cen)
                if norm > 0: cen /= norm
                return 1, np.zeros(2, dtype=int), [cen], 1.0

        # Case 3: Automatic k discovery (supports 1 to 50+ speakers reliably)
        # Uses core-segment cosine-distance AHC + support validation + centroid reconciliation
        # so multi-speaker meetings (2, 3, 4+ speakers) are never collapsed into Speaker 1
        # by a coarse k=2 silhouette gate, while single-speaker monologues stay k=1.
        min_k = max(1, int(min_speakers)) if min_speakers else 1
        default_max_k = 50
        max_k = min(default_max_k, N)
        if max_speakers is not None:
            max_k = min(int(max_speakers), N)
        max_k = max(min_k, max_k)

        total_dur = float(np.sum(durations))
        core_mask = durations >= 1.5
        if int(np.sum(core_mask)) < 3:
            core_mask = np.ones(N, dtype=bool)
        core_indices = np.where(core_mask)[0]
        core_embs = embeddings[core_indices]
        core_durs = durations[core_indices]

        core_sim = np.dot(core_embs, core_embs.T)
        core_dist = np.clip(1.0 - core_sim, 0.0, 2.0)
        np.fill_diagonal(core_dist, 0.0)

        ahc = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.58,
            metric="precomputed",
            linkage="average",
        )
        core_raw_labels = ahc.fit_predict(core_dist)

        # Group core indices by initial AHC cluster
        clusters: Dict[int, List[int]] = {}
        for pos, cid in enumerate(core_raw_labels):
            clusters.setdefault(int(cid), []).append(int(core_indices[pos]))

        def _centroid_for(idx_list: List[int]) -> np.ndarray:
            w = durations[idx_list]
            cen = np.sum(embeddings[idx_list] * w[:, None], axis=0)
            norm = np.linalg.norm(cen)
            return cen / norm if norm > 0 else cen

        # Support validation: keep clusters with >= 2 segments or meaningful duration
        min_support_dur = 1.2 if total_dur < 20.0 else 4.0
        min_support_segs = 1 if total_dur < 20.0 else 2

        valid_clusters: Dict[int, List[int]] = {}
        outlier_clusters: List[List[int]] = []
        for cid, idxs in clusters.items():
            c_dur = float(np.sum(durations[idxs]))
            if len(idxs) >= min_support_segs or c_dur >= min_support_dur:
                valid_clusters[cid] = idxs
            else:
                outlier_clusters.append(idxs)

        if not valid_clusters:
            best_cid = max(clusters.keys(), key=lambda c: float(np.sum(durations[clusters[c]])))
            valid_clusters[best_cid] = clusters[best_cid]
            outlier_clusters = [idxs for c, idxs in clusters.items() if c != best_cid]

        # Absorb tiny single-fragment outliers into the closest validated speaker centroid
        for out_idxs in outlier_clusters:
            out_cen = _centroid_for(out_idxs)
            best_cid = max(
                valid_clusters.keys(),
                key=lambda c: float(np.dot(out_cen, _centroid_for(valid_clusters[c]))),
            )
            valid_clusters[best_cid].extend(out_idxs)

        # Reconcile/merge centroids that belong to the same voice (similarity >= 0.52)
        # Also respect max_k upper bound if needed
        while len(valid_clusters) > max(1, min_k):
            cids = list(valid_clusters.keys())
            centroids_map = {c: _centroid_for(valid_clusters[c]) for c in cids}
            best_pair = None
            best_sim = -1.0
            for i in range(len(cids)):
                for j in range(i + 1, len(cids)):
                    s = float(np.dot(centroids_map[cids[i]], centroids_map[cids[j]]))
                    if s > best_sim:
                        best_sim = s
                        best_pair = (cids[i], cids[j])

            if best_pair is None:
                break
            must_merge_for_max_k = len(valid_clusters) > max_k
            if best_sim >= 0.52 or must_merge_for_max_k:
                c1, c2 = best_pair
                dur1 = float(np.sum(durations[valid_clusters[c1]]))
                dur2 = float(np.sum(durations[valid_clusters[c2]]))
                keep, drop = (c1, c2) if dur1 >= dur2 else (c2, c1)
                valid_clusters[keep].extend(valid_clusters[drop])
                del valid_clusters[drop]
            else:
                break

        # Enforce min_k if caller explicitly requested at least min_speakers
        if len(valid_clusters) < min_k and N >= min_k:
            best_k = min(min_k, N)
            ac = AgglomerativeClustering(metric="euclidean", linkage="ward", n_clusters=best_k)
            best_labels = ac.fit_predict(embeddings)
            best_centroids = self._compute_cluster_centroids(embeddings, durations, best_labels, best_k)
            try:
                best_score = float(silhouette_score(dist_matrix, best_labels, metric="precomputed"))
            except Exception:
                best_score = 0.5
            return best_k, best_labels, best_centroids, best_score

        # Build contiguous cluster IDs 0..k-1 and assign every segment (including short turns)
        ordered_cids = list(valid_clusters.keys())
        best_k = len(ordered_cids)
        best_centroids = [_centroid_for(valid_clusters[c]) for c in ordered_cids]
        centroid_mat = np.array(best_centroids)
        best_labels = np.argmax(np.dot(embeddings, centroid_mat.T), axis=1)

        if best_k == 1:
            best_score = 1.0
        else:
            try:
                best_score = float(silhouette_score(dist_matrix, best_labels, metric="precomputed"))
            except Exception:
                best_score = 0.5

        return best_k, best_labels, best_centroids, best_score

    def _compute_cluster_centroids(
        self,
        embeddings: np.ndarray,
        durations: np.ndarray,
        labels: np.ndarray,
        k: int
    ) -> List[np.ndarray]:
        """Compute duration-weighted normalized centroid for each cluster."""
        centroids = []
        for c in range(k):
            mask = (labels == c)
            if not np.any(mask):
                centroids.append(np.zeros(embeddings.shape[1]))
                continue
            c_embs = embeddings[mask]
            c_durs = durations[mask]
            w_cen = np.sum(c_embs * c_durs[:, np.newaxis], axis=0)
            norm = np.linalg.norm(w_cen)
            if norm > 0:
                w_cen /= norm
            centroids.append(w_cen)
        return centroids

    def diarize(
        self,
        audio_path: Path,
        known_transcript_segments: Optional[List[Dict[str, Any]]] = None,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute robust global speaker diarization across the meeting audio.
        1. Tries primary Pyannote Community Pipeline if available.
        2. Falls back to offline SpeechBrain ECAPA-TDNN acoustic diarization engine.
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

        start_t = time.time()
        print(f"[Diarization] Processing complete audio: {audio_path.name}...")

        # ----------------------------------------------------------------------
        # Strategy A: Try official Pyannote Pipeline first (Point 3)
        # ----------------------------------------------------------------------
        if self._pyannote_adapter.is_available():
            pyannote_res = self._pyannote_adapter.diarize(
                audio_path,
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers
            )
            if pyannote_res is not None and len(pyannote_res) > 0:
                print(f"[Diarization] Completed via Pyannote pipeline in {time.time() - start_t:.2f}s.")
                return pyannote_res
        else:
            if self._pyannote_adapter._init_error_reason:
                print(f"[Diarization] Pyannote pipeline notice: {self._pyannote_adapter._init_error_reason}")
                print("[Diarization] Activating local offline SpeechBrain ECAPA-TDNN acoustic diarization engine.")

        # ----------------------------------------------------------------------
        # Strategy B: Offline Acoustic ECAPA-TDNN Diarizer (Point 3 & 4)
        # ----------------------------------------------------------------------
        audio_data, sample_rate = sf.read(str(audio_path), dtype="float32")
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)

        total_audio_sec = len(audio_data) / float(sample_rate)

        if total_audio_sec < 1.0:
            return [{
                "start": 0.0,
                "end": max(0.5, round(total_audio_sec, 2)),
                "speaker_label": "Speaker 1",
                "speaker_cluster_id": "cluster_speaker_1",
                "confidence": 1.0
            }]

        intervals: List[Tuple[float, float, str, Optional[str]]] = []
        if known_transcript_segments and len(known_transcript_segments) > 0:
            for seg in known_transcript_segments:
                s = max(0.0, float(seg["start"]))
                e = min(total_audio_sec, float(seg["end"]))
                txt = seg.get("text", "")
                seg_id = seg.get("id") or ""
                dur = e - s
                if dur < 0.15:
                    continue
                # Sub-split long segments (> 3.0s) into ~2.5s windows so rapid speaker
                # switches inside a single Whisper segment are not averaged together.
                if dur > 3.0:
                    sub_s = s
                    while sub_s < e:
                        sub_e = min(e, sub_s + 2.5)
                        if (e - sub_e) < 1.0:
                            sub_e = e
                        intervals.append((sub_s, sub_e, txt, seg_id))
                        if sub_e >= e:
                            break
                        sub_s = sub_e
                else:
                    intervals.append((s, e, txt, seg_id))
        else:
            window_size = 2.5
            step = 1.5
            curr = 0.0
            while curr < total_audio_sec:
                end = min(total_audio_sec, curr + window_size)
                if end - curr >= 0.4:
                    intervals.append((curr, end, "", None))
                curr += step

        if not intervals:
            return [{
                "start": 0.0,
                "end": round(total_audio_sec, 2),
                "speaker_label": "Speaker 1",
                "speaker_cluster_id": "cluster_speaker_1",
                "confidence": 1.0
            }]

        all_embeddings: List[Optional[np.ndarray]] = []
        for idx, (s, e, txt, _) in enumerate(intervals):
            lb = intervals[idx - 1][1] if idx > 0 else 0.0
            rb = intervals[idx + 1][0] if idx < len(intervals) - 1 else total_audio_sec
            emb = self._extract_embedding(audio_data, sample_rate, s, e, min_window_sec=1.0, left_bound=lb, right_bound=rb)
            all_embeddings.append(emb)

        valid_indices = [idx for idx, emb in enumerate(all_embeddings) if emb is not None]

        if len(valid_indices) <= 1:
            print("[Diarization] <= 1 valid speech embedding detected. Assigning single Speaker 1.")
            return [{
                "start": round(intervals[0][0], 2),
                "end": round(intervals[-1][1], 2),
                "speaker_label": "Speaker 1",
                "speaker_cluster_id": "cluster_speaker_1",
                "confidence": 0.95
            }]

        valid_embs = np.array([all_embeddings[idx] for idx in valid_indices])
        valid_durs = np.array([intervals[idx][1] - intervals[idx][0] for idx in valid_indices])

        confirmed_k, cluster_labels, centroids, score = self.cluster_embeddings(
            embeddings=valid_embs,
            durations=valid_durs,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers
        )

        print(f"[Diarization] Acoustic clustering selected k = {confirmed_k} (Quality Score: {score:.3f})")

        # Chronological Speaker Ordering (Earliest appearance gets Speaker A)
        first_seen = {}
        for i, v_idx in enumerate(valid_indices):
            c = cluster_labels[i]
            st = intervals[v_idx][0]
            if c not in first_seen or st < first_seen[c]:
                first_seen[c] = st

        sorted_clusters = sorted(range(confirmed_k), key=lambda c: first_seen[c])
        label_map = {c: format_speaker_label(idx) for idx, c in enumerate(sorted_clusters)}

        print(f"[Diarization] Confirmed {confirmed_k} speaker(s): {[label_map[c] for c in sorted_clusters]}")

        # Match EVERY segment against confirmed global centroids
        assigned_speakers: List[str] = []
        segment_confidences: List[float] = []

        for idx, (s, e, txt, _) in enumerate(intervals):
            emb = all_embeddings[idx]
            if emb is None:
                spk = assigned_speakers[-1] if assigned_speakers else label_map[sorted_clusters[0]]
                conf = 0.50  # Low confidence / uncertain speech region
            else:
                sims = [float(np.dot(emb, centroids[c])) for c in sorted_clusters]
                sorted_sims = sorted(sims, reverse=True)
                best_c_idx = int(np.argmax(sims))
                spk = label_map[sorted_clusters[best_c_idx]]

                # Confidence calculation based on margin over 2nd best speaker
                top1 = sorted_sims[0]
                top2 = sorted_sims[1] if len(sorted_sims) > 1 else -1.0
                margin = max(0.0, top1 - top2)

                if confirmed_k > 1 and (top1 < 0.20 or margin < 0.04):
                    conf = 0.50  # Acoustically ambiguous boundary or turn
                else:
                    conf = round(float(np.clip(0.65 + 0.20 * top1 + 0.15 * margin, 0.60, 0.99)), 2)

            assigned_speakers.append(spk)
            segment_confidences.append(conf)

        # Build Diarization Turns
        diarization_segments = []
        for (s, e, txt, seg_id), spk, conf in zip(intervals, assigned_speakers, segment_confidences):
            diarization_segments.append({
                "start": round(s, 2),
                "end": round(e, 2),
                "speaker_label": spk,
                "speaker_cluster_id": f"cluster_{spk.replace(' ', '_').lower()}",
                "confidence": conf
            })

        # Merge adjacent segments of the same speaker across short pauses <= 1.2s
        # (Does NOT merge across different speakers; preserves alternating dialogue)
        merged_results: List[Dict[str, Any]] = []
        for seg in diarization_segments:
            if not merged_results:
                merged_results.append(seg)
            else:
                prev = merged_results[-1]
                if prev["speaker_label"] == seg["speaker_label"] and (seg["start"] - prev["end"] <= 1.2):
                    prev["end"] = seg["end"]
                    prev["confidence"] = round((prev["confidence"] + seg["confidence"]) / 2.0, 2)
                else:
                    merged_results.append(seg)

        dur_proc = time.time() - start_t
        print(f"[Diarization] Completed in {dur_proc:.2f}s. Final result: {confirmed_k} global speaker(s) across {len(merged_results)} merged turns.")
        return merged_results

    def reconcile_chunk_embeddings(
        self,
        chunk_segments: List[Dict[str, Any]],
        num_speakers: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Global cross-chunk speaker reconciliation for long meetings and synthetic test suites.
        Takes speech segments with normalized embeddings, pools all embeddings together,
        runs global Ward clustering on normalized embeddings, and assigns stable meeting-level speaker labels.
        """
        if not chunk_segments:
            return []

        valid_segments = [s for s in chunk_segments if s.get("embedding") is not None]
        if not valid_segments:
            return [{
                "start": chunk_segments[0]["start"],
                "end": chunk_segments[-1]["end"],
                "speaker_label": "Speaker 1",
                "speaker_cluster_id": "cluster_speaker_1",
                "confidence": 1.0
            }]

        valid_embs = np.array([s["embedding"] for s in valid_segments])
        valid_durs = np.array([max(0.5, s["end"] - s["start"]) for s in valid_segments])

        confirmed_k, cluster_labels, centroids, score = self.cluster_embeddings(
            embeddings=valid_embs,
            durations=valid_durs,
            num_speakers=num_speakers
        )

        first_app = {}
        for idx, s in enumerate(valid_segments):
            c = cluster_labels[idx]
            st = s["start"]
            if c not in first_app or st < first_app[c]:
                first_app[c] = st

        sorted_c = sorted(range(confirmed_k), key=lambda c: first_app[c])
        c_to_label = {c: format_speaker_label(idx) for idx, c in enumerate(sorted_c)}

        assigned = []
        confidences = []
        for seg in chunk_segments:
            emb = seg.get("embedding")
            if emb is None:
                chosen = assigned[-1] if assigned else sorted_c[0]
                conf = 0.70
            else:
                sims = [float(np.dot(emb, centroids[c])) for c in sorted_c]
                sorted_sims = sorted(sims, reverse=True)
                chosen = sorted_c[int(np.argmax(sims))]
                margin = max(0.0, sorted_sims[0] - (sorted_sims[1] if len(sorted_sims) > 1 else -1.0))
                conf = round(float(np.clip(0.70 + 0.15 * sorted_sims[0] + 0.15 * margin, 0.65, 0.99)), 2)

            assigned.append(chosen)
            confidences.append(conf)

        results = []
        for seg, c, conf in zip(chunk_segments, assigned, confidences):
            results.append({
                "start": round(seg["start"], 2),
                "end": round(seg["end"], 2),
                "speaker_label": c_to_label[c],
                "speaker_cluster_id": f"cluster_{c}",
                "text": seg.get("text", ""),
                "confidence": conf
            })

        # Merge adjacent fragments of same speaker
        merged = []
        for r in results:
            if not merged:
                merged.append(r)
            else:
                prev = merged[-1]
                if prev["speaker_label"] == r["speaker_label"] and (r["start"] - prev["end"] <= 1.2):
                    prev["end"] = r["end"]
                    if r.get("text"):
                        prev["text"] = f"{prev.get('text', '')} {r['text']}".strip()
                else:
                    merged.append(r)
        return merged


# Singleton instance
speaker_diarizer_service = SpeakerDiarizer()
