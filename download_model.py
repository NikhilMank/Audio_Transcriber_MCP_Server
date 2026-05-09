"""
Run once to download the pyannote diarization model for offline use.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 1 — Get a HuggingFace token (free)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  1. Sign in or create a free account at https://huggingface.co
  2. Go to Settings → Access Tokens → New token
  3. Name it anything, set Role to "Read", click Create
  4. Copy the token (starts with hf_...) and paste it in .env:
       HF_TOKEN=hf_xxxxxxxxxxxxxxxxxx

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 2 — Accept model terms (one-time, required)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Visit both pages while logged in and click "Agree and access repository":
  - https://huggingface.co/pyannote/speaker-diarization-3.1
  - https://huggingface.co/pyannote/segmentation-3.0

  Without accepting both, the download will fail with a 403 error.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 3 — Run this script
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  uv run python download_model.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 4 — Switch to offline mode in .env
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  DIARIZATION_MODEL=./models/speaker-diarization-3.1
  HF_TOKEN=   # can be left empty or removed
"""

from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).parent / ".env")

hf_token = os.environ.get("HF_TOKEN")
if not hf_token:
    raise SystemExit("HF_TOKEN not set in .env")

from huggingface_hub import snapshot_download

dest = Path(__file__).parent / "models" / "speaker-diarization-3.1"
print(f"Downloading to {dest} ...")

snapshot_download(
    repo_id="pyannote/speaker-diarization-3.1",
    token=hf_token,
    local_dir=str(dest),
)

print(f"\nDone. Update your .env:")
print(f"  DIARIZATION_MODEL=./models/speaker-diarization-3.1")
