from faster_whisper import WhisperModel

model = WhisperModel(
    "small",
    device="cuda",
    compute_type="auto"
)

file_path = r"C:\Users\nikhi\Desktop\Apaleo GmbH kennenlernen Gespräch.m4a"

print("Transcribing...")
segments, info = model.transcribe(file_path, beam_size=5, vad_filter=True)

print(f"Detected language: {info.language}\n")
print("Transcription:")
for segment in segments:
    print(f"[{segment.start:.1f}s -> {segment.end:.1f}s] {segment.text}")
