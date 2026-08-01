"""
Deepgram API smoke test — and a controlled keyterm experiment.

Two jobs, deliberately in one script:

1. Prove the key, the network, and both directions of audio work, before any
   of it is tangled up with the agent loop.
2. Answer the question the Playground could not: does `keyterm` prompting
   actually fix the vocabulary in THIS archive? The Playground only offers a
   live mic, so every retry is different audio — you end up comparing two
   variables at once. Here we send the identical WAV twice, changing only
   the keyterm list, and diff the two transcripts.

  python deepgram_check.py           # A/B the transcripts, then speak a line
  python deepgram_check.py --stt     # transcription only
  python deepgram_check.py --tts     # text-to-speech only

Needs a recording first:
  python voice_check.py --save --seconds 12
"""

import difflib
import io
import os
import sys
import time
import wave

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv

load_dotenv()

from deepgram import DeepgramClient

SAMPLE_PATH = "voice_sample.wav"
STT_MODEL = "nova-3"
TTS_MODEL = os.environ.get("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en")

# Vocabulary a general-purpose model has never seen. Read from .env rather
# than hardcoded: the list is personal to your archive, and it grows.
KEYTERMS = [
    term.strip()
    for term in os.environ.get("DEEPGRAM_KEYTERMS", "Joplin,JSONPath").split(",")
    if term.strip()
]

if not os.environ.get("DEEPGRAM_API_KEY"):
    sys.exit("DEEPGRAM_API_KEY is not set. Add it to .env (see .env.example).")

client = DeepgramClient()  # reads DEEPGRAM_API_KEY from the environment


def transcribe(audio: bytes, keyterms: list[str] | None = None) -> tuple[str, float]:
    """Run one Nova-3 pass over `audio`. Returns (transcript, seconds)."""
    started = time.perf_counter()
    response = client.listen.v1.media.transcribe_file(
        request=audio,
        model=STT_MODEL,
        smart_format=True,
        # The SDK takes a real list here and handles the repeated
        # `?keyterm=a&keyterm=b` encoding for us.
        keyterm=keyterms or None,
    )
    elapsed = time.perf_counter() - started
    alternatives = response.results.channels[0].alternatives
    return (alternatives[0].transcript if alternatives else ""), elapsed


def compare_keyterms() -> None:
    """Transcribe the same file with and without keyterms, and diff."""
    if not os.path.exists(SAMPLE_PATH):
        sys.exit(
            f"No {SAMPLE_PATH} found. Record one first:\n"
            f"  python voice_check.py --save --seconds 12"
        )

    audio = open(SAMPLE_PATH, "rb").read()
    print(f"Sending {SAMPLE_PATH} ({len(audio):,} bytes) to {STT_MODEL} twice.\n")

    plain, t1 = transcribe(audio)
    print(f"  without keyterms  ({t1:.2f}s)")
    print(f"    {plain or '(empty)'}\n")

    boosted, t2 = transcribe(audio, KEYTERMS)
    print(f"  with keyterms     ({t2:.2f}s)  {KEYTERMS}")
    print(f"    {boosted or '(empty)'}\n")

    if plain == boosted:
        print("  -> Identical. Keyterms changed nothing on this audio.")
        return

    # Word-level diff, so the effect is visible at a glance rather than
    # having to eyeball two long sentences for the one word that moved.
    print("  -> Differences (- plain / + boosted):")
    diff = difflib.ndiff(plain.split(), boosted.split())
    for token in diff:
        if token.startswith(("-", "+")):
            print(f"       {token}")


def speak(text: str) -> float:
    """Send `text` to Aura-2 and play the result. Returns seconds to audio."""
    started = time.perf_counter()
    # Ask for WAV/linear16 rather than the default MP3: sounddevice plays raw
    # PCM directly, so this avoids pulling in ffmpeg or a decoder just to
    # hear a sentence.
    chunks = client.speak.v1.audio.generate(
        text=text,
        model=TTS_MODEL,
        encoding="linear16",
        container="wav",
        sample_rate=24_000,
    )
    audio_bytes = b"".join(chunks)
    elapsed = time.perf_counter() - started

    with wave.open(io.BytesIO(audio_bytes), "rb") as f:
        frames = f.readframes(f.getnframes())
        rate = f.getframerate()

    samples = np.frombuffer(frames, dtype=np.int16)
    sd.play(samples, rate)
    sd.wait()
    return elapsed


if __name__ == "__main__":
    only_tts = "--tts" in sys.argv
    only_stt = "--stt" in sys.argv

    if not only_tts:
        compare_keyterms()

    if not only_stt:
        line = (
            "Voice check complete. I found three notes mentioning that project, "
            "and the most recent one is from last March."
        )
        print(f"\nSpeaking with {TTS_MODEL}...")
        print(f"  {line}")
        elapsed = speak(line)
        print(f"\n  Audio returned in {elapsed:.2f}s.")
