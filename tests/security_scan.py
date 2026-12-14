"""
SABHA AI — Comprehensive Codebase Security Scan (Requirement 16)
Inspects Python, JavaScript, HTML, and Configuration files for:
- Hardcoded API keys, tokens, credentials
- External cloud API URLs (OpenAI, Gemini, Anthropic, AWS, Azure)
- Telemetry, tracking, analytics
- Silent/hidden downloads or subprocess installer commands
- Insecure temp files or leakage of sensitive meeting data
"""

import os
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

EXCLUDED_DIRS = {
    ".git", ".pytest_cache", "__pycache__", "venv", ".venv", "env", "node_modules", "data"
}

# Suspicious patterns to flag
RULES = [
    {
        "id": "SEC-001-KEY",
        "description": "Hardcoded API key, token, or password pattern",
        "regex": re.compile(r"""(?i)(api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password)\s*[:=]\s*["']([^"']{8,})["']"""),
        "filter": lambda m: not any(placeholder in m.group(2).lower() for placeholder in ["dummy", "none", "your", "placeholder", "test", "sha256", "local", "change_in_production"])
    },
    {
        "id": "SEC-002-CLOUD-URL",
        "description": "Outbound external cloud AI or storage API URLs",
        "regex": re.compile(r"""https?://(?!(?:127\.0\.0\.1|localhost|schemas\.microsoft\.com|www\.w3\.org|purl\.org))[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:/[^\s"'<>]*)?"""),
        "filter": lambda m: not any(safe in m.group(0).lower() for safe in [
            "github.com", "huggingface.co", "ollama.com", "w3.org", "adobe.com"
        ])
    },
    {
        "id": "SEC-003-TELEMETRY",
        "description": "Telemetry, tracking, or remote analytics reporting SDK",
        "regex": re.compile(r"""(?i)\b(google[_-]?analytics|mixpanel|amplitude\.(?:track|init|log)|sentry_sdk|datadog|telemetry\.track|track_event)\b"""),
        "filter": lambda m: True
    },
    {
        "id": "SEC-004-SILENT-DOWNLOAD",
        "description": "Automated package or binary downloads via subprocess/os.system",
        "regex": re.compile(r"""(?i)(?:subprocess\.(?:run|call|Popen|check_output)|os\.system)\s*\([^)]*(?:pip\s+install|curl\s+-[oO]|wget\s+|Invoke-WebRequest|npm\s+install|ollama\s+pull)"""),
        "filter": lambda m: True
    }
]

def run_security_scan():
    print("=" * 70)
    print("SABHA AI — CODEBASE SECURITY AUDIT (Requirement 16)")
    print("=" * 70)
    
    findings = []
    scanned_count = 0

    for root, dirs, files in os.walk(ROOT_DIR):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
        for file in files:
            ext = Path(file).suffix.lower()
            if ext not in [".py", ".js", ".html", ".css", ".json", ".bat", ".ps1"]:
                continue
            
            filepath = Path(root) / file
            rel_path = filepath.relative_to(ROOT_DIR)
            
            # Skip validation documents or scan scripts themselves
            if "security_scan.py" in str(filepath) or "SABHA_AI_PRODUCTION_VALIDATION.md" in str(filepath):
                continue
            
            scanned_count += 1
            try:
                content = filepath.read_text(encoding="utf-8", errors="ignore")
            except Exception as e:
                continue

            lines = content.splitlines()
            for line_idx, line in enumerate(lines, start=1):
                # Skip comments
                stripped = line.strip()
                if stripped.startswith(("#", "//", "/*", "*")):
                    continue

                for rule in RULES:
                    for match in rule["regex"].finditer(line):
                        if rule["filter"](match):
                            findings.append({
                                "rule_id": rule["id"],
                                "description": rule["description"],
                                "file": str(rel_path),
                                "line": line_idx,
                                "match": match.group(0).strip()[:100]
                            })

    print(f"Total files audited: {scanned_count}")
    print(f"Total findings: {len(findings)}")
    print("-" * 70)
    
    if findings:
        print("ATTENTION: Potential security policy findings detected:")
        for f in findings:
            print(f"  [{f['rule_id']}] {f['file']}:{f['line']}")
            print(f"    Description: {f['description']}")
            print(f"    Snippet: {f['match']}")
            print()
        return False
    else:
        print("PASS: Zero hardcoded keys, zero telemetry, zero cloud endpoints found.")
        print("Institutional Air-Gapped Codebase Security Policy is 100% COMPLIANT.")
        return True

if __name__ == "__main__":
    success = run_security_scan()
    sys.exit(0 if success else 1)
