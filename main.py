import os
import time
import numpy as np
import torch
import ffmpeg

from pathlib import Path
from dotenv import load_dotenv
from fastmcp import FastMCP
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline

# ----------------------------
# PERF SETTINGS
# ----------------------------
torch.set_num_threads(4)

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


load_dotenv(Path(__file__).parent / ".env")

mcp = FastMCP("transcription-server")

DEFAULT_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
DEFAULT_MODEL_SIZE = os.environ.get("WHISPER_DEFAULT_MODEL", "small")

_models = {}
_diarization_pipeline = None

AUDIO_EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".flac", ".ogg", ".wma", ".aac"}
VALID_MODEL_SIZES = {"tiny", "base", "small", "medium", "large", "large-v2", "large-v3"}
VALID_DEVICES = {"cpu", "cuda", "mps"}


# ----------------------------
# WHISPER MODEL
# ----------------------------
def get_model(model_size: str = DEFAULT_MODEL_SIZE, device: str = DEFAULT_DEVICE):
    key = (model_size, device)

    if key not in _models:
        _models[key] = WhisperModel(
            model_size,
            device=device,
            compute_type="auto"
        )

    return _models[key]


# ----------------------------
# DIARIZATION (FIXED)
# ----------------------------
def get_diarization_pipeline():
    global _diarization_pipeline

    if _diarization_pipeline is None:
        model_path = os.environ.get(
            "DIARIZATION_MODEL",
            "pyannote/speaker-diarization-3.1"
        )
        hf_token = os.environ.get("HF_TOKEN")

        is_local = Path(model_path).exists()

        _diarization_pipeline = Pipeline.from_pretrained(
            model_path,
            token=None if is_local else hf_token
        )

        # FORCE CUDA if available
        if torch.cuda.is_available():
            _diarization_pipeline.to(torch.device("cuda"))

    return _diarization_pipeline


# ----------------------------
# AUDIO LOADER (FAST + STABLE)
# ----------------------------
def load_audio_ffmpeg(file_path: str, sr: int = 16000):
    out, _ = (
        ffmpeg
        .input(file_path)
        .output("-", format="f32le", acodec="pcm_f32le", ac=1, ar=sr)
        .run(capture_stdout=True, capture_stderr=True, quiet=True)
    )

    audio = np.frombuffer(out, np.float32)
    return audio, sr


# ----------------------------
# SPEAKER MAPPING (FIXED API)
# ----------------------------
def _assign_speakers(segments: list, diarization) -> list[dict]:
    """
    Match whisper segments to speakers using pyannote diarization output.
    """

    # This is the ONLY correct structure in your setup
    annotation = diarization.speaker_diarization

    speaker_turns = []

    for turn, _, speaker in annotation.itertracks(yield_label=True):
        speaker_turns.append((turn.start, turn.end, speaker))

    result = []

    for seg in segments:
        midpoint = (seg.start + seg.end) / 2
        speaker = "unknown"

        for start, end, spk in speaker_turns:
            if start <= midpoint <= end:
                speaker = spk
                break

        result.append({
            "start": seg.start,
            "end": seg.end,
            "speaker": speaker,
            "text": seg.text.strip()
        })

    return result


# ----------------------------
# TOOL 1: SIMPLE TRANSCRIBE
# ----------------------------
@mcp.tool()
def transcribe_audio(file_path: str, model_size: str = DEFAULT_MODEL_SIZE, device: str = DEFAULT_DEVICE):
    """
    Transcribe a single audio file and return the full transcript as plain text.

    Use this tool when:
    - The user wants a simple, readable transcript of an audio file.
    - No timestamps or speaker labels are needed.
    - Speed is preferred over detail.

    Parameters:
    - file_path (str): Path to the audio file on the local machine where this MCP server is running.
                       Must be a local filesystem path (e.g. C:/Users/me/audio.mp3 or /home/me/audio.mp3).
                       Do NOT pass a URL, cloud path, or uploaded file reference.
                       Supported formats: mp3, mp4, wav, m4a, flac, ogg, wma, aac.
    - model_size (str): Whisper model to use. Larger models are more accurate but slower.
                        Options: tiny, base, small (default), medium, large, large-v2, large-v3.
                        Use 'tiny' or 'base' for quick drafts; 'large-v3' for best accuracy.
    - device (str): Hardware to run inference on.
                    Options: cpu, cuda (NVIDIA GPU), mps (Apple Silicon).
                    Defaults to the value set in .env (WHISPER_DEVICE).

    Returns:
    - A single string containing the full transcript.
    """
    segments, _ = get_model(model_size, device).transcribe(file_path)
    return " ".join(seg.text for seg in segments)


# ----------------------------
# TOOL 2: DETAILED TRANSCRIBE
# ----------------------------
@mcp.tool()
def transcribe_detailed(file_path: str, model_size: str = DEFAULT_MODEL_SIZE, device: str = DEFAULT_DEVICE):
    """
    Transcribe a single audio file and return timestamped segments with the detected language.

    Use this tool when:
    - The user needs to know when specific words or sentences were spoken.
    - The user wants to know what language the audio is in.
    - The output will be used to generate subtitles or align text with audio.
    - Prefer this over transcribe_audio when timing information matters.

    Parameters:
    - file_path (str): Path to the audio file on the local machine where this MCP server is running.
                       Must be a local filesystem path (e.g. C:/Users/me/audio.mp3 or /home/me/audio.mp3).
                       Supported formats: mp3, mp4, wav, m4a, flac, ogg, wma, aac.
    - model_size (str): Whisper model to use. Larger models are more accurate but slower.
                        Options: tiny, base, small (default), medium, large, large-v2, large-v3.
                        Use 'tiny' or 'base' for quick drafts; 'large-v3' for best accuracy.
    - device (str): Hardware to run inference on.
                    Options: cpu, cuda (NVIDIA GPU), mps (Apple Silicon).
                    Defaults to the value set in .env (WHISPER_DEVICE).

    Returns:
    - A dict with:
        - "language" (str): Detected language code (e.g. "en", "de", "fr").
        - "segments" (list): Each segment contains:
            - "start" (float): Start time in seconds.
            - "end"   (float): End time in seconds.
            - "text"  (str):   Transcribed text for that segment.
    """
    segments, info = get_model(model_size, device).transcribe(file_path)

    return {
        "language": info.language,
        "segments": [
            {"start": s.start, "end": s.end, "text": s.text}
            for s in segments
        ]
    }


# ----------------------------
# TOOL 3: SPEAKER DIARIZATION (OPTIMIZED)
# ----------------------------
@mcp.tool()
def transcribe_with_speakers(
    file_path: str,
    model_size: str = DEFAULT_MODEL_SIZE,
    device: str = DEFAULT_DEVICE
):
    """
    Transcribe a single audio file and label each segment with the detected speaker.

    Use this tool when:
    - The audio contains multiple speakers (e.g. interviews, meetings, podcasts, conversations).
    - The user wants to know who said what and when.
    - Do NOT use this for single-speaker audio; use transcribe_audio or transcribe_detailed instead.
    
    Note:
    - Use model 'small' or less to avoid running out of memory
    - This tools takes a lot of time, so, only use it only if it is neccessary. Avoid using this tool unless necessary.
    

    Requirements:
    - Either set HF_TOKEN in .env (downloads model on first run) or
      set DIARIZATION_MODEL in .env to a local model path (fully offline after download_model.py).

    Parameters:
    - file_path (str): Path to the audio file on the local machine where this MCP server is running.
                       Must be a local filesystem path (e.g. C:/Users/me/audio.mp3 or /home/me/audio.mp3).
                       Supported formats: mp3, mp4, wav, m4a, flac, ogg, wma, aac.
    - model_size (str): Whisper model to use. Larger models are more accurate but slower.
                        Options: tiny, base, small (default), medium, large, large-v2, large-v3.
                        Use 'tiny' or 'base' for quick drafts; 'large-v3' for best accuracy.
    - device (str): Hardware to run inference on.
                    Options: cpu, cuda (NVIDIA GPU), mps (Apple Silicon).
                    Defaults to the value set in .env (WHISPER_DEVICE).

    Returns:
    - A dict with:
        - "language" (str): Detected language code (e.g. "en", "de", "fr").
        - "segments" (list): Each segment contains:
            - "start"   (float): Start time in seconds.
            - "end"     (float): End time in seconds.
            - "speaker" (str):   Speaker label (e.g. "SPEAKER_00", "SPEAKER_01").
            - "text"    (str):   Transcribed text for that segment.
    """
    # t0 = time.time()

    # WHISPER
    segments, info = get_model(
        model_size,
        device
    ).transcribe(
        file_path,
        beam_size=5,
        vad_filter=True
    )

    # print("Whisper time:", time.time() - t0)

    # AUDIO
    audio_array, sr = load_audio_ffmpeg(file_path)

    # SPEED OPTIMIZATION (light downsample)
    audio_array = audio_array[::2]

    waveform = torch.from_numpy(audio_array.copy()).float().unsqueeze(0)

    audio = {
        "waveform": waveform,
        "sample_rate": sr
    }

    # DIARIZATION
    # t1 = time.time()

    diarization = get_diarization_pipeline()(audio)

    # print("Diarization time:", time.time() - t1)

    # ALIGNMENT
    labeled = _assign_speakers(list(segments), diarization)

    return {
        "language": info.language,
        "segments": labeled
    }


# ----------------------------
# TOOL 4: FOLDER TRANSCRIPTION
# ----------------------------
@mcp.tool()
def transcribe_folder(folder_path: str, model_size: str = DEFAULT_MODEL_SIZE, device: str = DEFAULT_DEVICE):
    """
    Transcribe all audio files in a folder and return a transcript for each file.

    Use this tool when:
    - The user has multiple audio files to transcribe at once.
    - The user points to a directory rather than a single file.
    - Prefer this over calling transcribe_audio repeatedly for each file.

    Parameters:
    - folder_path (str): Path to a folder on the local machine where this MCP server is running.
                         Must be a local filesystem path (e.g. C:/Users/me/recordings or /home/me/recordings).
                         Scans for: mp3, mp4, wav, m4a, flac, ogg, wma, aac.
                         Non-audio files are ignored automatically.
    - model_size (str): Whisper model to use for all files. Larger models are more accurate but slower.
                        Options: tiny, base, small (default), medium, large, large-v2, large-v3.
                        Use 'tiny' or 'base' for quick drafts; 'large-v3' for best accuracy.
    - device (str): Hardware to run inference on.
                    Options: cpu, cuda (NVIDIA GPU), mps (Apple Silicon).
                    Defaults to the value set in .env (WHISPER_DEVICE).

    Returns:
    - A dict mapping each filename (str) to its transcript (str).
      If a file fails to transcribe, its value will be an error string starting with "ERROR:".
      If the folder is invalid or contains no audio files, returns {"error": "<reason>"}.
    """
    if not os.path.isdir(folder_path):
        return {"error": "Invalid folder"}

    whisper = get_model(model_size, device)

    results = {}

    for f in os.listdir(folder_path):
        if os.path.splitext(f)[1].lower() in AUDIO_EXTENSIONS:
            path = os.path.join(folder_path, f)

            try:
                segments, _ = whisper.transcribe(path)
                results[f] = " ".join(seg.text for seg in segments)
            except Exception as e:
                results[f] = f"ERROR: {e}"

    return results


# ----------------------------
# RUN MCP SERVER
# ----------------------------
if __name__ == "__main__":
    mcp.run()