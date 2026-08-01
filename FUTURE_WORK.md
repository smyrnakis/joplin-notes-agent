# Future work

Ideas worth building next, roughly in order of how much they'd teach.

## Open question: keyterms over a streaming connection

The one unresolved result in the project. Deepgram's keyterm prompting fixed
domain-vocabulary recognition completely over the **batch** transcription
endpoint — a controlled A/B on the same WAV recovered every proper noun that
was otherwise being silently dropped (reproduce it with `deepgram_check.py`).

Over a **live streaming** connection, with the same keyterms, accuracy was
noticeably worse: terms moved from "deleted" to "mangled" rather than to
"correct". Two candidate explanations, with different consequences:

1. **Decoding context.** Batch sees the whole utterance; streaming commits
   incrementally with limited lookahead, so keyterm biasing has less to work
   with. If so, it's inherent and needs designing around.
2. **Audio quality.** The streaming test ran through a browser's microphone,
   with whatever automatic gain control, noise suppression and codec the
   browser negotiated. The batch test used clean 16 kHz mono PCM captured
   locally. If so, streaming from Python will be fine and the test rig was
   the problem.

The experiment: stream locally-captured 16 kHz audio with keyterms enabled
and compare against the batch result on identical input. That single test
decides which explanation holds, and it gates how far the voice interface can
go — everything below depends on streaming working well.

## Voice: a real conversation instead of push-to-talk

The current voice interface is turn-based and driven by us: press Enter,
record, transcribe, reason, speak. Two deeper integrations are possible, and
they answer the same question in opposite ways.

**Tools as functions.** Open a persistent connection to Deepgram's Voice
Agent API and let it own the conversation loop — end-of-speech detection,
the language model, and the spoken reply — while this codebase supplies only
the Joplin functions it calls. The tool schemas in `agent.py` already map
almost directly onto that format; it's a translation, not a redesign. Gains
natural turn-taking and barge-in. Costs the hand-written ReAct loop and the
system prompt's carefully tuned rules, since the platform's model does the
reasoning instead.

**The agent as the model.** Invert it: wrap `ask_agent()` behind an
OpenAI-compatible endpoint and point the Voice Agent's think provider at it,
so the platform handles only listening, turn-taking and speaking while this
agent stays the brain — multi-step tool use, self-correction and all.

Building both and measuring the difference — latency, how each handles a
question needing several tool calls, what breaks under interruption — is more
interesting than either one alone. It's a real architectural trade-off:
whether to let a platform's model call your tools, or keep your own reasoning
engine and let the platform handle only the voice.

Groundwork already in place: playback is fed from a callback-driven buffer,
which is what barge-in needs to flush mid-sentence.

## Retrieval and agent behaviour

- **A similarity floor for `semantic_search`.** It currently always returns
  `top_k` results even when nothing is close. Returning "nothing relevant
  found" below a threshold would let the agent say so plainly instead of
  presenting a weak match as an answer.
- **Incremental indexing.** `reindex` re-embeds the entire archive because the
  index format has no notion of an update. Embedding only notes whose
  `updated_time` is newer than the index would turn a multi-minute rebuild
  into a few seconds, and make it cheap enough to run automatically.
- **Answers written for the ear.** Terminal answers are structured for
  scanning — headings, lists, URLs — which is the wrong shape for speech. The
  voice layer flattens the formatting, but a genuinely spoken answer would be
  two or three sentences leading with the conclusion. A voice-specific system
  prompt would do it; the cost is that the agent stops being identical across
  both interfaces.
- **A local model via Ollama.** Only the client setup in `agent.py` changes;
  `joplin_tools.py` doesn't change at all. That's a good demonstration of why
  separating tools from the model matters — and the same principle the voice
  layer follows.

## Operations

- **Observability.** Write each `[step N] tool(...)` line to a timestamped log
  instead of only printing it, so a session can be traced afterwards.
- **Cumulative spend.** `status` reports token cost for the current process
  only. Persisting totals across runs would show what the project actually
  costs over a month.
- **Tests.** There are none. The tool dispatch layer, the Markdown-to-speech
  flattening and the error-message mapping are all pure functions and easy to
  cover; the audio path is not, which is why `voice_check.py` exists.
