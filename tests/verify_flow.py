import urllib.request
import json
import time

BASE_URL = "http://127.0.0.1:8765"

def verify_served():
    html = urllib.request.urlopen(f"{BASE_URL}/").read().decode("utf-8")
    checks = [
        "modal-meeting-name",
        "Meeting Completed",
        "Meeting Name",
        "[ CONTINUE ]",
        "post-meeting-title-input",
        "overview-speaker-transcript-container",
        "SPEAKER-WISE TRANSCRIPT",
        "overview-summary-text",
        "overview-keypoints-list",
        "overview-decisions-tbody",
        "overview-actions-tbody",
        "overview-deadlines-tbody",
        "overview-mom-markdown-editor"
    ]
    for c in checks:
        assert c in html, f"Missing in served HTML: {c}"
    print("[OK] All HTML elements verified in served page!")

    js = urllib.request.urlopen(f"{BASE_URL}/static/js/app.js").read().decode("utf-8")
    js_checks = [
        "endActiveMeeting",
        "submitPostMeetingName",
        "Physical Meeting",
        "renderOverviewSpeakerTranscript",
        "renderProcessingSteps",
        "openMeetingResults",
        "renderResultsHeader"
    ]
    for j in js_checks:
        assert j in js, f"Missing in served JS: {j}"
    print("[OK] All JS functions and flow logic verified in served JS!")

def verify_api_lifecycle():
    # 1. Start Meeting (Zero config, no meeting name asked before starting)
    start_req = urllib.request.Request(
        f"{BASE_URL}/api/meetings/start",
        data=json.dumps({
            "title": "Physical Meeting — Auto",
            "department": "Physical Room",
            "chair_person": "Chairperson",
            "location": "Room",
            "model_profile": "BALANCED",
            "language_code": "en"
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    start_res = json.loads(urllib.request.urlopen(start_req).read().decode("utf-8"))
    meeting_id = start_res["meeting_id"]
    print(f"[OK] Meeting started with zero pre-form. Meeting ID: {meeting_id}")

    time.sleep(1)

    # 2. Stop Meeting (Step 1)
    stop_req = urllib.request.Request(f"{BASE_URL}/api/meetings/{meeting_id}/stop", data=b"", headers={})
    stop_res = json.loads(urllib.request.urlopen(stop_req).read().decode("utf-8"))
    assert stop_res["meeting_status"] == "ENDED"
    assert "default_title" in stop_res
    print(f"[OK] Meeting stopped. Status: {stop_res['meeting_status']}, SHA-256: {stop_res.get('sha256_hash', 'N/A')[:16]}...")

    # 3. Continue Processing with Custom Meeting Name (Step 2 & 3)
    custom_name = "Monthly Department Review"
    continue_req = urllib.request.Request(
        f"{BASE_URL}/api/meetings/{meeting_id}/continue_processing",
        data=json.dumps({"title": custom_name}).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    cont_res = json.loads(urllib.request.urlopen(continue_req).read().decode("utf-8"))
    assert cont_res["status"] == "PROCESSING"
    assert cont_res["title"] == custom_name
    print(f"[OK] Meeting name updated to: '{cont_res['title']}'. Pipeline status: {cont_res['status']}.")

    # 4. Check processing status endpoint (Step 4)
    status_res = json.loads(urllib.request.urlopen(f"{BASE_URL}/api/meetings/{meeting_id}/processing_status").read().decode("utf-8"))
    print(f"[OK] Processing step: {status_res['current_step']}, Status: {status_res['status']}, Message: {status_res.get('step_message')}")

    # 5. Check meeting details endpoint (Step 6)
    meeting_details = json.loads(urllib.request.urlopen(f"{BASE_URL}/api/meetings/{meeting_id}").read().decode("utf-8"))
    assert meeting_details["title"] == custom_name
    print(f"[OK] Meeting verified for results page: Title='{meeting_details['title']}', Speakers={meeting_details['speakers_count']}")

if __name__ == "__main__":
    verify_served()
    verify_api_lifecycle()
