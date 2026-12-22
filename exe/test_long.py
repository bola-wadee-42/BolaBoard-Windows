"""Long-dictation chunking tests (synthetic audio, no model needed)."""
import ast, pathlib
import numpy as np

src = pathlib.Path(__file__).with_name("main.py").read_text(encoding="utf-8")
tree = ast.parse(src)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
          and n.name == "split_audio_chunks")
ns = {"np": np}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "main.py", "exec"), ns)
split = ns["split_audio_chunks"]
SR = 16000

# short audio unchanged
short = np.zeros(5 * SR, dtype=np.float32)
assert len(split(short, SR)) == 1

# 90 s: speech bursts with silence gaps; nothing may be dropped
rng = np.random.default_rng(7)
audio = (rng.standard_normal(90 * SR) * 0.3).astype(np.float32)
for gap_start in (24, 49, 74):  # 1 s silence near boundaries
    audio[gap_start * SR:(gap_start + 1) * SR] = 0
chunks = split(audio, SR)
assert len(chunks) >= 4, len(chunks)
assert all(len(c) <= 25 * SR for c in chunks), [len(c)/SR for c in chunks]
total = sum(len(c) for c in chunks)
assert total == len(audio), (total, len(audio))  # completeness: no samples lost
joined = np.concatenate(chunks)
assert np.array_equal(joined, audio)

# 3-minute continuous speech (no silence): still chunked, complete
audio2 = (rng.standard_normal(180 * SR) * 0.3).astype(np.float32)
chunks2 = split(audio2, SR)
assert len(chunks2) >= 8
assert sum(len(c) for c in chunks2) == len(audio2)
assert all(len(c) <= 25 * SR for c in chunks2)
print("long-dictation chunking tests OK:", len(chunks), "chunks/90s,",
      len(chunks2), "chunks/180s, zero samples dropped")
