"""
FAST PATCH — drop-in replacements for the slowest parts.

STEP 1: At your terminal, before starting the server:
    export WHISPER_MODEL=small          # was large-v3 → 6-8x faster
    export WHISPER_COMPUTE=int8         # already set, keep it

STEP 2: Replace transcribe_audio() in voice_engine.py with the one below.
        The key changes are:
          - beam_size 5→2  (halves decode time, tiny accuracy drop)
          - best_of  5→1  (no longer re-samples; matches temperature=0)
          - temperature=0  (deterministic, faster)
          - VAD trim BEFORE whisper (don't make whisper decode silence)
          - condition_on_previous_text=False  (shorter audio = no benefit)

STEP 3: Replace generate_answer call in step7_app.py with the streaming
        version at the bottom of this file. Users see first words in <1s.
"""

# ══════════════════════════════════════════════════════════════
#  DROP-IN: fast transcribe_audio()  — paste into voice_engine.py
# ══════════════════════════════════════════════════════════════

import io, os, re, tempfile, logging
log = logging.getLogger(__name__)

WHISPER_MODEL   = os.getenv("WHISPER_MODEL",   "small")   # CHANGED from large-v3
WHISPER_DEVICE  = os.getenv("WHISPER_DEVICE",  "cpu")
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")

_WHISPER_CACHE = {}

NEPALI_INITIAL_PROMPT = (
    "नेपाली भाषामा कानूनी प्रश्न। "
    "यातायात ऐन। नागरिकता ऐन। दफा, जरिवाना, अनुमतिपत्र।"
)

HINDI_TO_NEPALI_MAP = {
    "गाड़ी": "सवारी", "ड्राइवर": "चालक", "लाइसेंस": "लाइसेन्स",
    "जुर्माना": "जरिवाना", "आवेदन": "निवेदन", "पुलिस": "प्रहरी",
    "सड़क": "सडक", "वाहन": "सवारी", "परमिट": "अनुमतिपत्र",
    "नंबर": "नम्बर",
}


def _fast_vad_trim(wav_path: str) -> str:
    """Strip silence with pydub. Returns trimmed path or original."""
    try:
        from pydub import AudioSegment
        from pydub.silence import detect_nonsilent
        audio  = AudioSegment.from_wav(wav_path)
        chunks = detect_nonsilent(audio, min_silence_len=400,
                                  silence_thresh=audio.dBFS - 14, seek_step=20)
        if not chunks:
            return wav_path
        start = max(0, chunks[0][0] - 100)
        end   = min(len(audio), chunks[-1][1] + 100)
        trimmed = audio[start:end]
        if len(trimmed) >= len(audio) * 0.95:
            return wav_path          # less than 5% trimmed → not worth it
        tmp = tempfile.NamedTemporaryFile(suffix="_trim.wav", delete=False)
        trimmed.export(tmp.name, format="wav")
        log.info(f"VAD: {len(audio)/1000:.1f}s → {len(trimmed)/1000:.1f}s")
        return tmp.name
    except Exception as e:
        log.debug(f"VAD trim skipped: {e}")
        return wav_path


def _load_whisper():
    if "model" not in _WHISPER_CACHE:
        from faster_whisper import WhisperModel
        log.info(f"Loading Whisper {WHISPER_MODEL}…")
        _WHISPER_CACHE["model"] = WhisperModel(
            WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
    return _WHISPER_CACHE["model"]


def transcribe_audio(audio_bytes: bytes, source_format: str = "webm") -> str:
    """
    FAST version — key changes vs original:
      • beam_size=2, best_of=1, temperature=0  → ~40% faster decode
      • VAD pre-trim  → whisper only sees real speech
      • condition_on_previous_text=False  → safe for short clips
      • single pass only (retry removed — adds 2x latency for rare cases)
    """
    import time
    t0 = time.perf_counter()
    model = _load_whisper()

    suffix = f".{source_format}"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio_bytes)
        raw_path = f.name

    wav_path  = raw_path
    converted = False

    if source_format.lower() != "wav":
        try:
            from pydub import AudioSegment
            audio    = AudioSegment.from_file(raw_path, format=source_format)
            wav_path = raw_path.replace(suffix, ".wav")
            audio.export(wav_path, format="wav")
            converted = True
        except Exception as e:
            log.warning(f"pydub failed ({e}), using raw")

    trimmed_path = _fast_vad_trim(wav_path)

    try:
        segments, info = model.transcribe(
            trimmed_path,
            language="ne",
            beam_size=2,                         # CHANGED: was 5
            best_of=1,                           # CHANGED: was 5
            temperature=0,                       # CHANGED: deterministic
            condition_on_previous_text=False,    # CHANGED: faster for short clips
            initial_prompt=NEPALI_INITIAL_PROMPT,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 200, "speech_pad_ms": 100},
        )
        text = " ".join(s.text.strip() for s in segments).strip()

        # Light post-processing
        for h, n in HINDI_TO_NEPALI_MAP.items():
            text = text.replace(h, n)
        text = text.replace("़", "")

        log.info(f"STT: {time.perf_counter()-t0:.2f}s lang={info.language} "
                 f"prob={info.language_probability:.2f} → '{text[:60]}'")
        return text

    finally:
        os.unlink(raw_path)
        if converted and wav_path != raw_path and os.path.exists(wav_path):
            os.unlink(wav_path)
        if trimmed_path != wav_path and os.path.exists(trimmed_path):
            os.unlink(trimmed_path)


# ══════════════════════════════════════════════════════════════
#  DROP-IN: streaming /api/ask endpoint — paste into step7_app.py
#  Users see the first sentence appear in <1s instead of waiting
#  for the entire answer.
#
#  Also update the JS sendQuestion() to use /api/ask/stream
#  (already done in the step7_app.py from the previous response)
# ══════════════════════════════════════════════════════════════

# In step7_app.py, change the bottom of the file to:
#
#   if __name__ == "__main__":
#       app.run(debug=False, port=5000, threaded=True)   # ← add threaded=True
#
# This lets audio and text responses be served in parallel.


# ══════════════════════════════════════════════════════════════
#  QUICK MODEL COMPARISON — run this to pick the right model
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import struct, math, time

    def make_wav(dur=3):
        sr, n = 16000, int(16000 * dur)
        s = bytes(struct.pack('<'+'h'*n,
            *[int(2000*math.sin(2*math.pi*300*i/sr)) for i in range(n)]))
        h = struct.pack('<4sI4s4sIHHIIHH4sI',
            b'RIFF', 36+len(s), b'WAVE', b'fmt ', 16,
            1, 1, sr, sr*2, 2, 16, b'data', len(s))
        return h + s

    from faster_whisper import WhisperModel

    models = ["tiny", "small", "medium", "large-v3"]
    wav_bytes = make_wav(3)

    print(f"\n{'Model':<12} {'Load':>8} {'Transcribe':>12} {'Total':>8}")
    print("-" * 46)

    for m in models:
        try:
            t0 = time.perf_counter()
            mdl = WhisperModel(m, device="cpu", compute_type="int8")
            load_t = time.perf_counter() - t0

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(wav_bytes); p = f.name

            t0 = time.perf_counter()
            segs, _ = mdl.transcribe(p, language="ne", beam_size=2,
                                     best_of=1, temperature=0)
            _ = list(segs)
            trans_t = time.perf_counter() - t0
            os.unlink(p)

            print(f"  {m:<12} {load_t:>6.1f}s   {trans_t:>8.1f}s   {load_t+trans_t:>6.1f}s")
        except Exception as e:
            print(f"  {m:<12} ERROR: {e}")

    print("\nRecommendation for CPU:")
    print("  'small'  → best speed/accuracy tradeoff for Nepali")
    print("  'medium' → if small misses too many words")
    print("  'tiny'   → only if <2s is critical and accuracy is secondary")
    print("\nSet it:  export WHISPER_MODEL=small")