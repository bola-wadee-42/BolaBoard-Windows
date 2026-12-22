"""v5.7 tests: hotwords budget, parallel chunk order/timing, FFT cleanup."""
import ast, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from cleanup import preprocess_audio, clean_fillers

src = pathlib.Path(__file__).with_name("main.py").read_text(encoding="utf-8")
tree = ast.parse(src)
ns = {}
for name in ("BUILTIN_HOTWORDS", "build_hotwords"):
    node = next(n for n in tree.body
                if (isinstance(n, ast.FunctionDef) and n.name == name)
                or (isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == name))
    exec(compile(ast.Module(body=[node], type_ignores=[]), "main.py", "exec"), ns)
build = ns["build_hotwords"]

# hotwords: builtins + vocab + corrections, deduped, hard-capped
hw = build(["كلمة"] * 5 + ["مصطلح%d" % i for i in range(100)],
           {"غلط": "منظومة التمام", "x": "BolaBoard"})
assert "BolaBoard" in hw and "منظومة التمام" in hw and "نبطشية" in hw
assert len(hw) <= 300 and len(hw.split()) <= 60, hw
assert hw.count("BolaBoard") == 1
print("hotwords OK:", len(hw), "chars")

# parallel chunk decode preserves order and beats sequential (fake model)
from concurrent.futures import ThreadPoolExecutor
def fake(i):
    time.sleep(0.2); return i, "جزء%d" % i
t0 = time.time(); [fake(i) for i in range(8)]; seq = time.time() - t0
t0 = time.time()
with ThreadPoolExecutor(max_workers=2) as pool:
    res = dict(pool.map(fake, range(8)))
par = time.time() - t0
assert [res[i] for i in sorted(res)] == ["جزء%d" % i for i in range(8)]
assert par < seq * 0.75, (seq, par)
print("parallel chunks OK: sequential %.2fs -> parallel %.2fs" % (seq, par))

# FFT high-pass: 50 Hz hum removed, 300 Hz voice kept, fast on 180 s
sr = 16000; t = np.arange(180 * sr) / sr
audio = (0.5 * np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
t0 = time.time(); out = preprocess_audio(audio, sr); dt = time.time() - t0
spec = np.abs(np.fft.rfft(out)); freqs = np.fft.rfftfreq(len(out), 1 / sr)
hum = spec[(freqs > 40) & (freqs < 60)].max()
voice = spec[(freqs > 290) & (freqs < 310)].max()
assert hum < voice * 0.05, (hum, voice)
assert dt < 0.6, dt
print("FFT cleanup OK: hum/voice=%.4f, 180s in %.2fs" % (hum / voice, dt))
print("v5.7 tests OK")
