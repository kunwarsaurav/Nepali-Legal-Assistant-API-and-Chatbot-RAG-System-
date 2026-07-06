"""
diagnose.py — run this FIRST to see exactly where your 20s goes.
Usage:  python diagnose.py
"""
import time, os, tempfile, struct, math

def make_test_wav(duration_s=3):
    """Generate a silent WAV file to benchmark without real mic."""
    sr, n = 16000, int(16000 * duration_s)
    samples = bytes(struct.pack('<' + 'h' * n, *[int(3000 * math.sin(2*math.pi*440*i/sr)) for i in range(n)]))
    hdr = struct.pack('<4sI4s4sIHHIIHH4sI',
        b'RIFF', 36 + len(samples), b'WAVE', b'fmt ', 16,
        1, 1, sr, sr*2, 2, 16, b'data', len(samples))
    return hdr + samples

print("=" * 55)
print("  LATENCY DIAGNOSTIC — Nepali Legal RAG")
print("=" * 55)

# ── 1. Whisper model load ────────────────────────────────
print("\n[1] Whisper model load...")
t0 = time.perf_counter()
from faster_whisper import WhisperModel
import os
model_name = os.getenv("WHISPER_MODEL", "large-v3")
model = WhisperModel(model_name, device="cpu", compute_type="int8")
load_time = time.perf_counter() - t0
print(f"    Model: {model_name}")
print(f"    Load time: {load_time:.2f}s")

# ── 2. Whisper transcription ─────────────────────────────
print("\n[2] Whisper transcription (3s audio)...")
wav = make_test_wav(3)
with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
    f.write(wav); wav_path = f.name

t0 = time.perf_counter()
segs, info = model.transcribe(wav_path, language="ne", beam_size=5, best_of=5, temperature=0.1)
_ = list(segs)
whisper_time = time.perf_counter() - t0
print(f"    Transcription time: {whisper_time:.2f}s  (detected: {info.language})")
os.unlink(wav_path)

# ── 3. Whisper with beam_size=3 ──────────────────────────
print("\n[3] Whisper with beam_size=3 (faster setting)...")
with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
    f.write(wav if isinstance(wav, bytes) else make_test_wav(3)); wav_path = f.name
wav_bytes = make_test_wav(3)
with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
    f.write(wav_bytes); wav_path = f.name
t0 = time.perf_counter()
segs, info = model.transcribe(wav_path, language="ne", beam_size=3, best_of=3, temperature=0.1)
_ = list(segs)
whisper3_time = time.perf_counter() - t0
print(f"    Transcription time: {whisper3_time:.2f}s  (speedup: {whisper_time/whisper3_time:.1f}x)")
os.unlink(wav_path)

# ── 4. pydub webm conversion ─────────────────────────────
print("\n[4] pydub webm→wav conversion...")
try:
    from pydub import AudioSegment
    import io
    # Create a minimal real WAV and fake it as webm timing
    buf = io.BytesIO(make_test_wav(3))
    t0 = time.perf_counter()
    seg = AudioSegment.from_file(buf, format="wav")
    out = io.BytesIO(); seg.export(out, format="wav")
    pydub_time = time.perf_counter() - t0
    print(f"    pydub convert time: {pydub_time:.3f}s")
except Exception as e:
    print(f"    pydub not available: {e}")
    pydub_time = 0

# ── 5. Embedding ─────────────────────────────────────────
print("\n[5] Query embedding...")
try:
    from step5_rag_generate import get_embedder
    embedder = get_embedder()
    t0 = time.perf_counter()
    _ = embedder.encode(["हेल्मेट नलगाई कति जरिवाना?"])
    embed_time = time.perf_counter() - t0
    print(f"    Embed time: {embed_time:.3f}s")
except Exception as e:
    print(f"    (skipped — step5 not importable: {e})")
    embed_time = 0

# ── 6. Full RAG answer ───────────────────────────────────
print("\n[6] Full RAG generate_answer...")
try:
    from step5_rag_generate import generate_answer, load_dataset
    load_dataset("traffic")
    t0 = time.perf_counter()
    answer, conf, _, _ = generate_answer("हेल्मेट नलगाई कति जरिवाना?", "traffic")
    rag_time = time.perf_counter() - t0
    print(f"    RAG time: {rag_time:.2f}s  (conf={conf:.0%})")
    print(f"    Answer[:80]: {answer[:80]}")
except Exception as e:
    print(f"    (skipped: {e})")
    rag_time = 0

# ── SUMMARY ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  SUMMARY")
print("=" * 55)
rows = [
    ("Whisper load (one-time)", load_time),
    (f"Whisper transcribe ({model_name})", whisper_time),
    ("Whisper transcribe (beam=3)", whisper3_time),
    ("pydub convert", pydub_time),
    ("Embedding", embed_time),
    ("Full RAG pipeline", rag_time),
]
for label, t in rows:
    bar = "█" * int(t * 2)
    print(f"  {label:<35} {t:>6.2f}s  {bar}")

print(f"\n  BOTTLENECK: ", end="")
biggest = max(rows[1:], key=lambda x: x[1])
print(f"{biggest[0]} ({biggest[1]:.2f}s)")
print("\n  RECOMMENDED ACTION:")
if whisper_time > 5:
    print("  → Switch WHISPER_MODEL to 'small' or 'medium'")
    print("    export WHISPER_MODEL=small && python step7_app.py")
if rag_time > 5:
    print("  → Your LLM is slow — check step5_rag_generate.py model")
print()