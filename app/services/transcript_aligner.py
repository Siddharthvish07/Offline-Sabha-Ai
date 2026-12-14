"""
Sabha AI - Transcript & Speaker Alignment Subsystem
Performs temporal alignment between Faster-Whisper speech tokens and Pyannote/ECAPA speaker turns.
Produces Layer 4: Speaker-Wise Aligned Transcript with zero data destruction.
Preserves original words, timestamps, and segment IDs.
Never allows transcript merging to overwrite correct speaker IDs.
"""

import json
from typing import List, Dict, Any, Optional
from app.services.interfaces import TranscriptAlignmentServiceInterface


class TranscriptAligner(TranscriptAlignmentServiceInterface):
    def align(
        self,
        transcript_segments: List[Dict[str, Any]],
        diarization_segments: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Merge speech segments and diarization labels based on temporal intersection.
        Handles boundary-crossing segments using word timestamps where available,
        or proportional split across distinct speaker intervals.
        """
        if not transcript_segments:
            return []

        if not diarization_segments:
            # If no diarization available, assign default Speaker 1
            return [{
                "turn_index": idx,
                "speaker_label": "Speaker 1",
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
                "source_segment_ids": [seg.get("id") or str(seg.get("segment_index", idx))]
            } for idx, seg in enumerate(transcript_segments)]

        aligned_turns = []

        for seg in transcript_segments:
            t_start = float(seg["start"])
            t_end = float(seg["end"])
            text = seg["text"].strip()
            if not text:
                continue

            seg_id = seg.get("id") or str(seg.get("segment_index", 0))

            # Parse word timestamps if available
            words = seg.get("words")
            if not words and seg.get("words_json"):
                try:
                    words = json.loads(seg["words_json"])
                except Exception:
                    words = None

            # Calculate overlap with all diarization segments
            overlaps = []
            for d_seg in diarization_segments:
                d_start = float(d_seg["start"])
                d_end = float(d_seg["end"])
                spk = d_seg["speaker_label"]

                overlap = max(0.0, min(t_end, d_end) - max(t_start, d_start))
                if overlap > 0:
                    overlaps.append({
                        "speaker_label": spk,
                        "overlap": overlap,
                        "d_start": d_start,
                        "d_end": d_end
                    })

            # Check if this segment crosses multiple speaker boundaries
            # Group overlap by speaker
            speaker_overlap = {}
            for o in overlaps:
                spk = o["speaker_label"]
                speaker_overlap[spk] = speaker_overlap.get(spk, 0.0) + o["overlap"]

            distinct_speakers = [spk for spk, dur in speaker_overlap.items() if dur >= 0.8]

            # If segment crosses two distinct speakers and word timestamps exist, split words cleanly
            if len(distinct_speakers) >= 2 and words and len(words) >= 2:
                # Find the boundary timestamp between the two dominant speakers
                sorted_overlaps = sorted(overlaps, key=lambda x: x["d_start"])
                split_turns = self._split_segment_by_words(seg, words, sorted_overlaps)
                if split_turns:
                    aligned_turns.extend(split_turns)
                    continue

            # Default single assignment based on maximum temporal intersection
            best_speaker = "Speaker 1"
            max_overlap = -1.0

            for spk, dur in speaker_overlap.items():
                if dur > max_overlap:
                    max_overlap = dur
                    best_speaker = spk

            # If no direct overlap, pick closest diarization interval
            if max_overlap <= 0.0:
                min_dist = float("inf")
                for d_seg in diarization_segments:
                    d_center = (d_seg["start"] + d_seg["end"]) / 2.0
                    t_center = (t_start + t_end) / 2.0
                    dist = abs(d_center - t_center)
                    if dist < min_dist:
                        min_dist = dist
                        best_speaker = d_seg["speaker_label"]

            aligned_turns.append({
                "speaker_label": best_speaker,
                "start": round(t_start, 2),
                "end": round(t_end, 2),
                "text": text,
                "source_segment_id": seg_id
            })

        # Natural Utterance Segmentation:
        # Merge adjacent fragments of the same speaker ONLY if:
        # 1. Same speaker
        # 2. Gap is very short (<= 0.8s) indicating mid-sentence hesitation
        # 3. Previous segment does not end with sentence-final punctuation ('.', '?', '!', '।')
        # 4. Total merged duration does not exceed 18.0 seconds (readable statement duration)
        merged_turns = []
        turn_counter = 0

        for item in aligned_turns:
            if not merged_turns:
                merged_turns.append({
                    "turn_index": turn_counter,
                    "speaker_label": item["speaker_label"],
                    "start": item["start"],
                    "end": item["end"],
                    "text": item["text"],
                    "source_segment_ids": [item["source_segment_id"]]
                })
            else:
                prev = merged_turns[-1]
                gap = item["start"] - prev["end"]
                prev_text_stripped = prev["text"].strip()
                ends_with_sentence_punct = prev_text_stripped.endswith(('.', '?', '!', '।'))
                current_duration = prev["end"] - prev["start"]

                can_merge = (
                    prev["speaker_label"] == item["speaker_label"]
                    and gap <= 0.8
                    and not ends_with_sentence_punct
                    and (current_duration + (item["end"] - item["start"])) <= 18.0
                )

                if can_merge:
                    prev["end"] = item["end"]
                    prev["text"] = f"{prev['text']} {item['text']}"
                    if item["source_segment_id"] not in prev["source_segment_ids"]:
                        prev["source_segment_ids"].append(item["source_segment_id"])
                else:
                    turn_counter += 1
                    merged_turns.append({
                        "turn_index": turn_counter,
                        "speaker_label": item["speaker_label"],
                        "start": item["start"],
                        "end": item["end"],
                        "text": item["text"],
                        "source_segment_ids": [item["source_segment_id"]]
                    })

        return merged_turns

    def _split_segment_by_words(
        self,
        seg: Dict[str, Any],
        words: List[Dict[str, Any]],
        diar_overlaps: List[Dict[str, Any]]
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Split a single Faster-Whisper segment into multiple speaker turns
        using word-level timestamps when speech crosses speaker turns.
        """
        if not words or not diar_overlaps:
            return None

        seg_id = seg.get("id") or str(seg.get("segment_index", 0))

        # Assign each word to the diarization interval with closest / overlapping time
        word_speakers = []
        for w in words:
            w_start = float(w.get("start", 0.0))
            w_end = float(w.get("end", w_start + 0.1))
            w_mid = (w_start + w_end) / 2.0

            best_spk = None
            max_ov = -1.0
            for d in diar_overlaps:
                ov = max(0.0, min(w_end, d["d_end"]) - max(w_start, d["d_start"]))
                if ov > max_ov:
                    max_ov = ov
                    best_spk = d["speaker_label"]

            if not best_spk or max_ov <= 0.0:
                # Closest
                min_d = float("inf")
                for d in diar_overlaps:
                    d_mid = (d["d_start"] + d["d_end"]) / 2.0
                    dist = abs(d_mid - w_mid)
                    if dist < min_d:
                        min_d = dist
                        best_spk = d["speaker_label"]

            word_speakers.append((w, best_spk))

        # Group words into contiguous chunks of the same speaker
        sub_turns = []
        curr_spk = None
        curr_words = []

        for w, spk in word_speakers:
            if curr_spk is None:
                curr_spk = spk
                curr_words.append(w)
            elif spk == curr_spk:
                curr_words.append(w)
            else:
                # Flush previous
                sub_text = " ".join([cw.get("word", "").strip() for cw in curr_words]).strip()
                if sub_text:
                    sub_turns.append({
                        "speaker_label": curr_spk,
                        "start": round(float(curr_words[0].get("start", seg["start"])), 2),
                        "end": round(float(curr_words[-1].get("end", seg["end"])), 2),
                        "text": sub_text,
                        "source_segment_id": seg_id
                    })
                curr_spk = spk
                curr_words = [w]

        if curr_words:
            sub_text = " ".join([cw.get("word", "").strip() for cw in curr_words]).strip()
            if sub_text:
                sub_turns.append({
                    "speaker_label": curr_spk,
                    "start": round(float(curr_words[0].get("start", seg["start"])), 2),
                    "end": round(float(curr_words[-1].get("end", seg["end"])), 2),
                    "text": sub_text,
                    "source_segment_id": seg_id
                })

        return sub_turns if len(sub_turns) > 1 else None


# Singleton instance
transcript_aligner_service = TranscriptAligner()
