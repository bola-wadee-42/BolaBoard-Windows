"""v5.7.1 tests: scoped «لا قصدي» + chunk rescue (fake model)."""
import ast, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from cleanup import clean_fillers as c

# --- 1) self-correction never wipes a long dictation ---
long160 = " ".join("كلمة%d" % i for i in range(160)) + " لا قصدي أقول حاجة تانية"
out = c(long160)
assert out.startswith("كلمة0") and "كلمة151" in out, out[:80]
assert out.endswith("أقول حاجة تانية"), out[-40:]
assert len(out.split()) >= 150, len(out.split())
# correction at ~80% of a punctuated dictation: earlier sentences kept
sent = ". ".join("جملة رقم %d فيها كلام مهم" % i for i in range(10))
out = c(sent + ". هنروح بكرة لا قصدي بعده")
assert "جملة رقم 0" in out and "جملة رقم 9" in out and out.endswith("بعده"), out
assert "هنروح" not in out
# short cases unchanged
assert c("هنروح بكرة لا استنى قصدي بعده") == "بعده"
assert c("قصدي أقول إن الشغل خلص") == "أقول إن الشغل خلص"
assert c("أنا قصدي واضح من الأول") == "أنا قصدي واضح من الأول"
print("scoped قصدي OK: 160-word dictation keeps", len(c(long160).split()), "words")

# --- del_sentence deletes only last sentence (extract render_ops) ---
src = pathlib.Path(__file__).with_name("main.py").read_text(encoding="utf-8")
tree = ast.parse(src)
ns = {}
for name in ("parse_commands", "render_ops", "_norm_word",
             "PHRASE_COMMANDS", "SINGLE_PUNCT", "COMMAND_PREFIXES", "_NORM"):
    node = next((n for n in tree.body
                 if (isinstance(n, ast.FunctionDef) and n.name == name)
                 or (isinstance(n, ast.Assign)
                     and getattr(n.targets[0], "id", "") == name)), None)
    if node is not None:
        exec(compile(ast.Module(body=[node], type_ignores=[]), "main.py", "exec"), ns)
if "_norm_word" not in ns:  # may be defined with different shape; find it
    raise SystemExit("_norm_word not found")
doc, _ = ns["render_ops"](
    ns["parse_commands"]("جملة أولى مهمة جدا. جملة تانية غلط امسح الجملة الأخيرة"), [])
assert "جملة أولى مهمة جدا" in doc and "تانية" not in doc, doc
long_doc = " ".join("كلمة%d" % i for i in range(60))
doc, _ = ns["render_ops"](
    ns["parse_commands"](long_doc + " امسح الجملة الأخيرة"), [])
assert "كلمة0" in doc and len(doc.split()) >= 35, doc[:80]
print("del_sentence scoped OK")

# --- 2) chunk rescue: failure/empty in one chunk keeps the rest ---
# Extract _transcribe_chunk_rescue + _transcribe_audio logic via a fake
# class using the real methods' source.
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
           and any(isinstance(m, ast.FunctionDef)
                   and m.name == "_transcribe_chunk_rescue" for m in n.body))
methods = [m for m in cls.body if isinstance(m, ast.FunctionDef)
           and m.name in ("_transcribe_chunk_rescue", "_transcribe_audio")]
ns2 = {"SAMPLE_RATE": 16000, "log": lambda *a: None,
       "preprocess_audio": lambda a, sr: a,
       "split_audio_chunks": lambda a, sr: a,  # audio = list of chunks
       "time": __import__("time")}
fake = ast.ClassDef(name="Fake", bases=[], keywords=[], body=methods,
                    decorator_list=[])
ast.fix_missing_locations(fake)
exec(compile(ast.Module(body=[fake], type_ignores=[]), "main.py", "exec"), ns2)
Fake = ns2["Fake"]

class Boom(Fake):
    def __init__(self, plan):
        self.plan = plan  # chunk id -> list of outcomes
        self.calls = {}
    def _transcribe_one(self, chunk, beam=None, prompt=None):
        cid = chunk[0]
        n = self.calls.get(cid, 0); self.calls[cid] = n + 1
        outcome = self.plan[cid][min(n, len(self.plan[cid]) - 1)]
        if outcome == "BOOM":
            raise RuntimeError("cuda exploded")
        return outcome

sr = 16000
def chunk(cid, secs=10):
    return [cid] + [0.0] * (secs * sr)

# chunk 7 of 9 always explodes; chunk 3 empty then ok on retry
plan = {i: ["نص%d" % i] for i in range(9)}
plan[6] = ["BOOM", "BOOM"]
plan[2] = ["", "نص2"]
app = Boom(plan)
out = app._transcribe_audio([chunk(i) for i in range(9)])
for i in (0, 1, 2, 3, 4, 5, 7, 8):
    assert "نص%d" % i in out, (i, out)
assert app.calls[6] == 2 and app.calls[2] == 2, app.calls  # retried once
print("chunk rescue OK: 8/9 chunks typed despite chunk 7 exploding:", out)

# transient failure recovers fully
plan = {0: ["BOOM", "تمام"], 1: ["خلص"]}
app = Boom(plan)
out = app._transcribe_audio([chunk(0), chunk(1)])
assert out == "تمام خلص", out
print("transient chunk failure recovered OK")
print("v5.7.1 tests OK")
