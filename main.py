from fastmcp import FastMCP
from faster_whisper import WhisperModel

mcp = FastMCP("transcription-server")

model = None

def get_model():
    global model
    if model is None:
        model = WhisperModel("small", device="cuda", compute_type="auto")
    return model

@mcp.tool()
def transcribe_audio(file_path: str) -> str:
    """
    Transcribe audio files from the given path.
    """
    segments, info = get_model().transcribe(
        file_path,
        beam_size=5,
        vad_filter=True
    )

    return " ".join(seg.text for seg in segments)


@mcp.tool()
def transcribe_detailed(file_path: str) -> dict:
    """
    Transcribe with timestamps + detected language from the given path.
    """
    segments, info = get_model().transcribe(file_path)

    return {
        "language": info.language,
        "segments": [
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text
            }
            for seg in segments
        ]
    }


if __name__ == "__main__":
    mcp.run()