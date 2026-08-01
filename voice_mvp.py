"""
Tier 1 — a push-to-talk voice front-end for the existing notes agent.

  mic -> Nova-3 (prerecorded) -> ask_agent() -> Aura-2 -> speakers

The point of this tier is how little it touches. `agent.py`, `joplin_tools.py`
and `semantic_search.py` are imported and called, never modified: the ReAct
loop does not know it is being spoken to. Everything voice-specific — mic
capture, keyterm prompting, flattening Markdown that would otherwise be read
aloud as literal hashes and asterisks — lives here.

  python voice_mvp.py

At the prompt, press Enter to speak your question, or just type it instead.
A spoken question always gets a spoken answer. A typed question gets a typed
answer, unless you ask for it out loud — see SPEAK_REQUEST below.
"""

import io
import os
import re
import sys
import threading
import time
import wave

import numpy as np
from colorama import init as colorama_init, Fore, Style
from dotenv import load_dotenv

load_dotenv()

try:
    import sounddevice as sd
    from deepgram import DeepgramClient
except ImportError as e:
    # This is the default entry point via `joplin`, so a text-only install
    # lands here first. Say which install is missing rather than opening
    # with a traceback from inside a package the user never mentioned.
    sys.exit(
        f"The voice interface needs a package that isn't installed ({e.name}).\n"
        "  pip install -r requirements-voice.txt\n"
        "\n"
        "Or use the text-only agent:  python agent.py   (joplin --text)"
    )

# Imported, not modified — the same entry point the text REPL uses.
from agent import ask_agent, handle_command, render_markdown_ansi
from service_status import explain

colorama_init(autoreset=True)

SAMPLE_RATE = 16_000  # linear16 mono, what Nova-3 wants and what we record
TTS_SAMPLE_RATE = 24_000
STT_MODEL = "nova-3"
TTS_MODEL = os.environ.get("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en")

# Project names, jargon and acronyms a general-purpose speech model has never
# seen. Not optional polish: without them Nova-3 silently DELETES unfamiliar
# proper nouns, leaving a fluent sentence that means something else entirely —
# far worse than a visible misspelling, because nothing looks wrong. Run
# deepgram_check.py to see the A/B on your own voice.
#
# Set DEEPGRAM_KEYTERMS in .env to your own vocabulary; the default below is
# only a placeholder, since one person's jargon isn't anyone else's.
KEYTERMS = [
    term.strip()
    for term in os.environ.get("DEEPGRAM_KEYTERMS", "Joplin,JSONPath").split(",")
    if term.strip()
]

# Deliberately narrow. "tell me about X" is how you'd phrase an ordinary typed
# question, so it must NOT trigger speech; only an explicit request for audio
# does. Speaking a question is itself an unambiguous request, and bypasses this.
SPEAK_REQUEST = re.compile(
    r"\b(aloud|out loud|dictate|speak|say it|read it back|use voice)\b", re.IGNORECASE
)

if not os.environ.get("DEEPGRAM_API_KEY"):
    sys.exit("DEEPGRAM_API_KEY is not set. Add it to .env (see .env.example).")

dg = DeepgramClient()


def record_until_enter() -> np.ndarray | None:
    """
    Capture mic audio until the user presses Enter again.

    Open-ended rather than a fixed duration: real questions vary from three
    seconds to fifteen, and a fixed window either truncates the long ones or
    pads every short one with dead air that Nova-3 still has to chew through.
    """
    chunks: list[np.ndarray] = []

    def callback(indata, frames, time_info, status):
        # indata is reused by PortAudio between callbacks — copy or the
        # buffer is overwritten before we ever concatenate it.
        chunks.append(indata.copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback
    ):
        input(f"{Fore.RED}  ● recording — Enter to stop {Fore.RESET}")

    if not chunks:
        return None
    return np.concatenate(chunks)


def to_wav_bytes(audio: np.ndarray) -> bytes:
    """Wrap raw int16 samples in a WAV container, in memory."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(audio.tobytes())
    return buffer.getvalue()


def transcribe(audio: np.ndarray) -> str:
    """Nova-3 prerecorded, with this archive's vocabulary boosted."""
    response = dg.listen.v1.media.transcribe_file(
        request=to_wav_bytes(audio),
        model=STT_MODEL,
        smart_format=True,
        keyterm=KEYTERMS or None,
    )
    alternatives = response.results.channels[0].alternatives
    return alternatives[0].transcript.strip() if alternatives else ""


def to_speakable(text: str) -> str:
    """
    Flatten the agent's terminal Markdown into something worth hearing.

    agent.py's system prompt asks for Markdown because its output is rendered
    in a terminal; a speech synthesiser reads the syntax out as words. This
    strips it in the voice layer rather than rewriting that prompt, keeping
    this tier's claim honest — the agent itself is untouched.

    URLs get replaced rather than removed: hearing a long path spelled out
    character by character is useless, but silently dropping it leaves a
    sentence that dangles ("the note includes a direct link to:"). The
    printed answer still shows the real URL — only speech is abridged.
    """
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)  # ## headings
    text = re.sub(r"^\s*```.*$", "", text, flags=re.MULTILINE)  # fence lines
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"<?https?://\S+>?", "a link", text)  # bare URLs
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)  # blockquotes
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)  # bullets
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Give every list item a sentence ending. A line reading "3. 20260723
    # call 2" has no terminal punctuation, so Aura-2 runs it straight into
    # the next item's number — you hear "call 2 4" as one breath. A full
    # stop is all it takes to get a pause between items.
    spoken_lines = []
    for line in text.split("\n"):
        line = line.rstrip()
        if line and line[-1] not in ".!?:;,":
            line += "."
        spoken_lines.append(line)

    return "\n".join(spoken_lines).strip()


def speak(text: str) -> tuple[float, float]:
    """
    Stream Aura-2 to the speakers as it arrives.

    Returns (seconds_to_first_audio, seconds_of_playback) — kept apart on
    purpose. Timing the whole thing as one number conflated Deepgram's
    generation latency with how long the answer simply takes to say, and the
    second was swamping the first by 30x.

    Playback is callback-driven rather than a blocking `stream.write()` loop.
    The write() version silently DROPPED audio: Deepgram delivers a 70-second
    clip in a few seconds, writes stopped back-pressuring once PortAudio's
    buffer filled, and `stream.stop()` discarded the rest — a long answer cut
    off mid-sentence with no error. Here the callback pulls from a shared
    buffer at exactly playback rate, so the producer can run as far ahead as
    it likes. That buffer is also what barge-in will flush in Tier 2.

    `container="none"` gives raw PCM instead of a WAV, so there is no header
    to wait for and bytes can be appended straight to the buffer.
    """
    buffer = bytearray()
    read_pos = 0
    lock = threading.Lock()
    producing = True
    finished = threading.Event()

    def callback(outdata, frames, time_info, status):
        nonlocal read_pos
        wanted = frames * 2  # int16
        with lock:
            available = len(buffer) - read_pos
            take = min(wanted, available)
            chunk = bytes(buffer[read_pos : read_pos + take])
            read_pos += take
            drained = not producing and read_pos >= len(buffer)

        samples = np.frombuffer(chunk, dtype=np.int16)
        outdata[: len(samples), 0] = samples
        if len(samples) < frames:
            # Underrun: pad with silence rather than repeating stale audio.
            outdata[len(samples) :, 0] = 0
            if drained:
                raise sd.CallbackStop

    stream = sd.OutputStream(
        samplerate=TTS_SAMPLE_RATE,
        channels=1,
        dtype="int16",
        callback=callback,
        finished_callback=finished.set,
    )

    started = time.perf_counter()
    first_audio = None
    leftover = b""
    stream.start()

    try:
        for chunk in dg.speak.v1.audio.generate(
            text=text,
            model=TTS_MODEL,
            encoding="linear16",
            container="none",
            sample_rate=TTS_SAMPLE_RATE,
        ):
            if not chunk:
                continue
            if first_audio is None:
                first_audio = time.perf_counter() - started

            # A chunk boundary can land mid-sample; carry the odd byte over
            # rather than letting every later frame shift by one byte.
            data = leftover + chunk
            usable = len(data) - (len(data) % 2)
            leftover = data[usable:]
            with lock:
                buffer.extend(data[:usable])
    finally:
        with lock:
            producing = False
            queued = (len(buffer) - read_pos) / 2 / TTS_SAMPLE_RATE

        # Wait out whatever is still queued, with slack for scheduling — but
        # bounded, so a callback that never reaches CallbackStop can't wedge
        # the REPL waiting on an event that will not be set.
        finished.wait(timeout=queued + 10)
        stream.close()

    total = time.perf_counter() - started
    first_audio = first_audio or total
    return first_audio, total - first_audio


def handle_turn(question: str, stt_seconds: float = 0.0, say_it: bool = True) -> None:
    """Run one question through the agent, print it, optionally speak it."""
    started = time.perf_counter()
    answer = ask_agent(question)
    agent_seconds = time.perf_counter() - started

    # Print the real answer — URLs, formatting and all. Only speech gets the
    # abridged version, so nothing is actually lost from the transcript.
    print(f"\n{Fore.MAGENTA}agent>{Fore.RESET} {render_markdown_ansi(answer)}\n")

    if not say_it:
        print(
            f"{Style.DIM}  stt {stt_seconds:.1f}s | agent {agent_seconds:.1f}s "
            f"| not spoken (add 'out loud' to hear it){Style.NORMAL}\n"
        )
        return

    try:
        gen_seconds, speech_seconds = speak(to_speakable(answer))
    except Exception as e:
        # The answer is already on screen, so a TTS failure costs the audio,
        # not the reply — say what broke and keep the session alive.
        print(f"{Fore.RED}  (couldn't speak it) {explain(e)}{Fore.RESET}\n")
        return

    print(
        f"{Style.DIM}  stt {stt_seconds:.1f}s | agent {agent_seconds:.1f}s | "
        f"tts {gen_seconds:.1f}s | speech {speech_seconds:.1f}s | "
        f"to-first-sound {stt_seconds + agent_seconds + gen_seconds:.1f}s"
        f"{Style.NORMAL}\n"
    )


def main() -> None:
    print("Voice notes agent (Enter to speak, Enter to stop).")
    print(f"{Style.DIM}Or type a question instead. 'quit' to exit.{Style.NORMAL}\n")

    while True:
        try:
            typed = input(f"{Fore.GREEN}you> {Fore.RESET}").strip()
        except EOFError:
            break

        if typed.lower() in {"quit", "exit"}:
            break

        if typed:
            # `help`, `status` and `reindex` are handled locally here exactly
            # as in the text REPL — instant, free, and never spoken. `status`
            # in particular is how you check credit before a long session.
            if handle_command(typed):
                continue
            # Typed path: same agent, same pipeline, but silent by default.
            handle_turn(typed, say_it=bool(SPEAK_REQUEST.search(typed)))
            continue

        audio = record_until_enter()
        if audio is None or np.abs(audio).max() < 300:
            print(f"{Style.DIM}  (silence — nothing captured){Style.NORMAL}\n")
            continue

        started = time.perf_counter()
        try:
            question = transcribe(audio)
        except Exception as e:
            print(f"{Fore.RED}  (transcription failed) {explain(e)}{Fore.RESET}\n")
            continue
        stt_seconds = time.perf_counter() - started

        if not question:
            print(f"{Style.DIM}  (no transcript){Style.NORMAL}\n")
            continue

        print(f"{Fore.CYAN}  heard>{Fore.RESET} {question}")
        handle_turn(question, stt_seconds)


if __name__ == "__main__":
    main()
