"""
Sabha AI - Desktop Application Launcher
Boots the local FastAPI server and launches in native standalone application window mode.
"""

import sys
import time
import os
import subprocess
import webbrowser
import threading
from pathlib import Path

# Set working directory to project root
BASE_DIR = Path(__file__).resolve().parent
os.chdir(str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR))

from app.config import DEFAULT_HOST, DEFAULT_PORT

def find_edge_browser():
    """Look for standard Microsoft Edge executable on Windows for chromeless desktop app window mode"""
    possible_paths = [
        Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Edge/Application/msedge.exe"
    ]
    for p in possible_paths:
        if p.exists():
            return str(p)
    return None

def launch_desktop_window(url: str):
    """Wait for server to bind and launch native-feeling application window"""
    time.sleep(1.2)
    edge_exe = find_edge_browser()
    if edge_exe:
        print(f"[Desktop Launcher] Launching Sabha AI in dedicated desktop window via {edge_exe}...")
        try:
            subprocess.Popen([
                edge_exe,
                f"--app={url}",
                "--window-size=1400,920",
                "--app-id=SabhaAI.GovernmentDesktop"
            ])
            return
        except Exception as e:
            print(f"[Desktop Launcher] Error launching Edge app mode: {e}")

    # Fallback to default browser
    print(f"[Desktop Launcher] Opening in default browser: {url}")
    webbrowser.open(url)

if __name__ == "__main__":
    import uvicorn

    server_url = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
    print("=" * 65)
    print("              SABHA AI — DESKTOP APPLICATION")
    print("    Government-Grade Offline Meeting Intelligence Platform")
    print("=" * 65)
    print(f"[*] Starting local server at: {server_url}")
    print("[*] Mode: STRICT OFFLINE AIR-GAPPED")
    print("[*] Loading AI models & local database...")

    # Spawn desktop window in separate thread
    threading.Thread(target=launch_desktop_window, args=(server_url,), daemon=True).start()

    # Start Uvicorn Server
    uvicorn.run(
        "app.main:app",
        host=DEFAULT_HOST,
        port=DEFAULT_PORT,
        log_level="info",
        reload=False
    )
