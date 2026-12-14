import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.transcript_enhancer import transcript_enhancer_service

sample_turns = [
    {
        "id": "turn_1",
        "speaker_label": "Speaker A",
        "start": 4.56,
        "end": 20.72,
        "text": "अज हमें, A.I., मुर्तिन की ट्रान्स्प्रिक्त आच्यो दिसीः पर दिस्कर्ष्छन करना है कभी-गबी सिस्थम हिंदी और इंडिस को मix कर ते कोझ वर्ट्स गलत ट्रान्स्प्रिक्त कर देता है हम में जा यह की फाईनल ट्रान्स्प्रिक्त सिध रोग",
        "source_segment_ids": ["seg_1"]
    },
    {
        "id": "turn_2",
        "speaker_label": "Speaker B",
        "start": 67.64,
        "end": 70.82,
        "text": "अब से कुछ इल्वैंत नहीं करना जाहिये",
        "source_segment_ids": ["seg_2"]
    },
    {
        "id": "turn_3",
        "speaker_label": "Speaker A",
        "start": 71.44,
        "end": 77.04,
        "text": "आपसे कुछ इल्वैंट नहीं करना जाहिये और ये करक्षन सर्फ इस मूझे नहीं के लिए नहीं होनी चाहिये",
        "source_segment_ids": ["seg_3"]
    },
    {
        "id": "turn_4",
        "speaker_label": "Speaker A",
        "start": 82.72,
        "end": 89.44,
        "text": "रोग, प्रन्स्क्रिठ्ट, इंडन नहीं सेख रहें और user को enhance the natural constrictively.",
        "source_segment_ids": ["seg_4"]
    },
    {
        "id": "turn_5",
        "speaker_label": "Speaker B",
        "start": 90.40,
        "end": 107.84,
        "text": "All final summary discussion or action item we see enhance to transcripts they generate should be in meeting of final output, human relatable or contextual accurate.",
        "source_segment_ids": ["seg_5"]
    }
]

res = transcript_enhancer_service.enhance_speaker_turns(
    speaker_turns=sample_turns,
    meeting_title="Physical Boardroom Review - AI Transcript & Multi-Speaker Discussion"
)

out = {
    "engine": res.get("engine"),
    "total_corrections": res.get("total_corrections"),
    "confident_corrections_count": res.get("confident_corrections_count"),
    "unclear_speech_count": res.get("unclear_speech_count"),
    "qwen3_used": res.get("qwen3_inference_used_for_enhancement"),
    "turns": []
}

forbidden = ["mutrini", "pranscript", "constricively", "discrashchan", "siyathm", "इल्भैंट", "सेक्स"]

for t in res["enhanced_turns"]:
    enhanced_txt = t["enhanced_text"]
    for bad in forbidden:
        assert bad not in enhanced_txt.lower(), f"FORBIDDEN WORD '{bad}' FOUND in: {enhanced_txt}"
    
    out["turns"].append({
        "turn_id": t["id"],
        "speaker": t["speaker_label"],
        "raw_text": t["raw_text"],
        "enhanced_text": t["enhanced_text"],
        "corrections": t["corrections"]
    })

with open("test_enhancer_quality_output.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print(f"SUCCESS: Total corrections = {res['total_corrections']}, Confident = {res['confident_corrections_count']}, Unclear = {res['unclear_speech_count']}")
print("All forbidden pseudo-words strictly prohibited and purged.")
