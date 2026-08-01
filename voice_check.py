"""
Audio plumbing smoke test — run this BEFORE any Deepgram code.

Capturing and playing mic audio on Windows is the single most likely source
of friction in the voice work (PortAudio device indexes, exclusive-mode
drivers, a "default" input that is actually a disconnected headset). This
script isolates that: no API key, no network, no LLM. If this works, every
later failure is a Deepgram or agent problem, not a driver problem.

  python voice_check.py            # list devices, record 4s, play it back
  python voice_check.py --list     # just list devices and exit
  python voice_check.py --save     # also write voice_sample.wav

`--save` gives you a file to upload to the Deepgram Playground's
pre-recorded page, and a fixture to replay against the API later so
transcription bugs can be debugged without a live mic in the loop.

Records at 16 kHz mono int16 deliberately: that is exactly the format the
Deepgram streaming endpoints want (`linear16`), so we validate the real
thing rather than something we would have to resample later.
"""

import sys
import wave

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000  # what Deepgram's linear16 streaming expects
CHANNELS = 1
SECONDS = 4
SAMPLE_PATH = "voice_sample.wav"


def list_devices() -> None:
    """Print every audio device, marking the current defaults."""
    default_in, default_out = sd.default.device
    print("\nAudio devices (* = current default):\n")
    for i, dev in enumerate(sd.query_devices()):
        marks = ""
        if i == default_in:
            marks += " *IN"
        if i == default_out:
            marks += " *OUT"
        print(
            f"  [{i:>2}] {dev['name'][:52]:<52} "
            f"in:{dev['max_input_channels']} out:{dev['max_output_channels']}{marks}"
        )
    print(f"\n  Host API: {sd.query_hostapis(sd.query_devices(default_in)['hostapi'])['name']}")


def save_wav(audio: np.ndarray, path: str = SAMPLE_PATH) -> None:
    """Write int16 mono samples out as a plain WAV, via the stdlib only."""
    with wave.open(path, "wb") as f:
        f.setnchannels(CHANNELS)
        f.setsampwidth(2)  # int16
        f.setframerate(SAMPLE_RATE)
        f.writeframes(audio.tobytes())
    print(f"Wrote {path}")


def record_and_play(seconds: int = SECONDS, save: bool = False) -> int:
    """
    Record `seconds` of mic audio, report the signal level, play it back.

    The level check matters more than the playback: a mic that is muted or
    pointed at the wrong device returns a perfectly valid array of near-zero
    samples, and Deepgram would answer that with an empty transcript and no
    error — a confusing failure to debug later.
    """
    print(f"\nRecording {seconds}s at {SAMPLE_RATE} Hz — say something now...")
    audio = sd.rec(
        int(seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
    )
    sd.wait()

    peak = int(np.abs(audio).max())
    rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
    # int16 full scale is 32767; anything under ~1% of that is silence.
    print(f"Captured {len(audio):,} samples — peak {peak} / 32767, rms {rms:.0f}")

    if peak < 300:
        print("\n  ! That is silence. The mic is muted, or the default input")
        print("    device is not the one you spoke into. Run with --list and")
        print("    check which device is marked *IN.")
        return 1

    if save:
        save_wav(audio)

    print("Playing it back...")
    sd.play(audio, SAMPLE_RATE)
    sd.wait()
    print("\n  OK — capture and playback both work.")
    return 0


if __name__ == "__main__":
    list_devices()
    if "--list" in sys.argv:
        sys.exit(0)

    # `--seconds N` — a 4s default is fine for "testing, one two three", but
    # too short to read out a real query full of awkward technical vocabulary.
    seconds = SECONDS
    if "--seconds" in sys.argv:
        seconds = int(sys.argv[sys.argv.index("--seconds") + 1])

    sys.exit(record_and_play(seconds=seconds, save="--save" in sys.argv))
