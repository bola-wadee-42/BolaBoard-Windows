"""
BolaDictation v2 — free, fully local Egyptian-Arabic dictation for Windows.

Press Ctrl+Alt+D anywhere, speak Egyptian Arabic, text appears LIVE while
you talk; press Ctrl+Alt+D again to finish.

Engine: faster-whisper with an Egyptian-dialect fine-tuned Whisper large-v3
(CTranslate2 int8), 100% local/offline after the first model download.
Typing: Win32 SendInput with KEYEVENTF_UNICODE (types Arabic directly into
Edge / Notepad / Word / chat boxes — no clipboard needed), with clipboard
paste as fallback.

Voice commands (spoken, never typed):
  امسح الجملة الأخيرة / امسح آخر جملة   delete the last dictated sentence
  امسح آخر كلمة                        delete the last dictated word
  امسح ده                              delete the last dictated chunk
  سطر جديد                             new line
  فقرة جديدة                           new paragraph
  نقطة / فاصلة / علامة استفهام / علامة تعجب / همزة
                                       insert . ، ؟ ! ء
  (also: اعمل هنا نقطة / حط هنا فاصلة / اعمل همزة ...)

Run:  BolaDictation.exe   (or: py main.py)
"""

import glob
import json
import os
import re
import site
import sys
import threading
import time
from datetime import datetime
from pathlib import Path


def _register_cuda_dll_directories():
    """Make pip-installed / bundled cuBLAS+cuDNN DLLs findable on Windows."""
    if sys.platform != "win32":
        return
    roots = []
    if getattr(sys, "frozen", False):
        roots.append(os.path.dirname(sys.executable))
        roots.append(getattr(sys, "_MEIPASS", ""))
    try:
        roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        roots.append(site.getusersitepackages())
    except Exception:
        pass
    roots.extend(p for p in sys.path if p)
    # Frozen exe: also look in the user's own Python installs, where the
    # nvidia pip packages from v1 already live on Bola's laptop.
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        roots.extend(glob.glob(os.path.join(
            local, "Programs", "Python", "Python3*", "Lib", "site-packages")))
    seen = set()
    for root in roots:
        if not root:
            continue
        for bin_dir in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
            if bin_dir in seen or not os.path.isdir(bin_dir):
                continue
            seen.add(bin_dir)
            try:
                os.add_dll_directory(bin_dir)
            except Exception:
                pass
            if bin_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


_register_cuda_dll_directories()

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

if getattr(sys, "frozen", False):
    APP_DIR = Path(sys.executable).resolve().parent
else:
    APP_DIR = Path(__file__).resolve().parent
SETTINGS_PATH = APP_DIR / "settings.json"
HISTORY_PATH = APP_DIR / "history.txt"

# Egyptian-dialect fine-tune of Whisper large-v3 (CTranslate2 int8, ~1.6 GB).
# Reported Egyptian WER 23.9% vs 38.5% for stock large-v3 on the author's
# mixed Casablanca+MGB-3 test. Apache-2.0.
EGYPTIAN_MODEL = "dev-ahmedhany/whisper-large-v3-arabic-ft-v3-ct2-int8"

DEFAULT_SETTINGS = {
    "model": EGYPTIAN_MODEL,
    "language": "ar",
    "hotkey": "ctrl+alt+d",
    "auto_punctuation": True,
    "device": "auto",            # auto | cuda | cpu
    "compute_type": "auto",      # auto = int8_float16 (GPU) / int8 (CPU)
    "beep": True,
    "streaming": True,           # live text while speaking
    "voice_commands": True,
    "initial_prompt": "كلام باللهجة المصرية العامية، وممكن يكون فيه كلمات إنجليزي في النص زي ما بنتكلم في مصر.",
    "hold_to_talk": False,       # True: hold Ctrl+Alt+D while speaking
    "visual_indicator": True,    # small floating dot: red=recording
    "clipboard_history": True,   # Ctrl+Alt+V opens history picker
    "autostart": False,
}
FALLBACKS = [("large-v3-turbo", "cuda", "float16"), ("small", "cpu", "int8")]
SAMPLE_RATE = 16000

try:
    import winsound
except Exception:
    winsound = None

try:
    import numpy as np
    import sounddevice as sd
    from pynput import keyboard as pynput_keyboard
except ImportError as exc:
    print("Missing a required package: {}".format(exc.name))
    print("Install everything with:  py -m pip install -r requirements.txt")
    sys.exit(1)

try:
    import pyperclip
except Exception:
    pyperclip = None


def load_settings():
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as fh:
                user = json.load(fh)
            if isinstance(user, dict):
                settings.update(user)
        except Exception as exc:
            print("Warning: could not read settings.json ({}). Using defaults.".format(exc))
    return settings


def load_vocab():
    """Personal words from vocab.txt (one per line) bias recognition."""
    try:
        p = APP_DIR / "vocab.txt"
        if p.exists():
            words = [w.strip() for w in p.read_text(encoding="utf-8").splitlines()
                     if w.strip() and not w.startswith("#")]
            return words[:100]
    except Exception:
        pass
    return []


def load_snippets():
    """snippets.json: {"trigger phrase": "full text"} — say the trigger,
    the full text is typed instead."""
    try:
        p = APP_DIR / "snippets.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k).strip(): str(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


# ---------------------------------------------------------------------------
# Light post-processing — never rewrites his words.
# ---------------------------------------------------------------------------
ARABIC_QUESTION_OPENERS = {
    "هل", "ليه", "ازاي", "إزاي", "امتى", "إمتى", "فين", "مين", "ايه", "إيه",
    "كام", "لماذا", "كيف", "متى", "أين", "ماذا", "أنهي", "انهي",
}
CLOSING_MARKS = set(".?!؟…،,؛;:\"'”’)]}")


def post_process(text, auto_punctuation):
    text = " ".join(text.split()).strip()
    if not text or not auto_punctuation or len(text.split()) < 2:
        return text
    last = text[-1]
    if last in CLOSING_MARKS or not last.isalnum():
        return text
    first = text.replace("؟", " ").split()[0].strip(".,،؛:\"'()[]")
    return text + ("؟" if first in ARABIC_QUESTION_OPENERS else ".")


# ---------------------------------------------------------------------------
# Voice commands
# ---------------------------------------------------------------------------
# Normalise Arabic for matching only (typed text is never normalised).
_NORM = str.maketrans({"إ": "ا", "أ": "ا", "آ": "ا", "ة": "ه", "ى": "ي",
                       "ؤ": "و", "ئ": "ي", "ـ": ""})


def _norm_word(w):
    return w.translate(_NORM).strip(".,،؛:؟?!\"'()[]")


# Multi-word commands are distinctive -> always commands.
PHRASE_COMMANDS = [
    (("امسح", "الجمله", "الاخيره"), "del_sentence"),
    (("امسح", "اخر", "جمله"), "del_sentence"),
    (("امسح", "الجمله", "اللي", "فاتت"), "del_sentence"),
    (("امسح", "اخر", "كلمه"), "del_word"),
    (("امسح", "الكلمه", "الاخيره"), "del_word"),
    (("علامه", "استفهام"), "punct:؟"),
    (("علامه", "تعجب"), "punct:!"),
    (("سطر", "جديد"), "newline"),
    (("فقره", "جديده"), "paragraph"),
]
# Single-word punctuation: only a command at end of utterance, or after
# اعمل/حط (هنا). "نقطة مهمة" in normal speech must survive.
SINGLE_PUNCT = {"نقطه": ".", "فاصله": "،", "همزه": "ء"}
COMMAND_PREFIXES = {"اعمل", "حط", "حطي", "اكتب", "ضيف"}


def parse_commands(text):
    """Turn raw transcript into a list of ops.

    Ops: ("text", str) ("punct", ch) ("newline",) ("paragraph",)
         ("del_sentence",) ("del_word",) ("del_chunk",)
    Conservative: single-word punctuation commands only fire at the very
    end of the utterance or after اعمل/حط هنا; امسح ده only as a whole
    short utterance.
    """
    words = text.split()
    norm = [_norm_word(w) for w in words]
    ops = []
    buf = []

    def flush():
        if buf:
            ops.append(("text", " ".join(buf)))
            buf.clear()

    i = 0
    while i < len(words):
        # اعمل/حط (هنا) X  -> punctuation command
        if norm[i] in COMMAND_PREFIXES:
            j = i + 1
            if j < len(words) and norm[j] == "هنا":
                j += 1
            if j < len(words):
                two = tuple(norm[j:j + 2])
                matched = None
                for phrase, op in PHRASE_COMMANDS:
                    if two[:len(phrase)] == phrase and op.startswith("punct:"):
                        matched = (op, len(phrase))
                        break
                if matched:
                    flush(); ops.append(("punct", matched[0][6:]))
                    i = j + matched[1]; continue
                if norm[j] in SINGLE_PUNCT:
                    flush(); ops.append(("punct", SINGLE_PUNCT[norm[j]]))
                    i = j + 1; continue
        # multi-word commands anywhere
        hit = None
        for phrase, op in PHRASE_COMMANDS:
            if tuple(norm[i:i + len(phrase)]) == phrase:
                hit = (op, len(phrase)); break
        if hit:
            op, n = hit
            flush()
            if op.startswith("punct:"):
                ops.append(("punct", op[6:]))
            else:
                ops.append((op,))
            i += n; continue
        # امسح ده — only as a whole short utterance
        if norm[i] == "امسح" and i + 1 < len(words) and norm[i + 1] in ("ده", "دي", "كده"):
            if len(words) <= 3:
                flush(); ops.append(("del_chunk",)); i += 2; continue
        # bare single-word punctuation at end of utterance
        if norm[i] in SINGLE_PUNCT and i == len(words) - 1 and len(words) >= 2:
            flush(); ops.append(("punct", SINGLE_PUNCT[norm[i]])); i += 1; continue
        buf.append(words[i]); i += 1
    flush()
    return ops


def render_ops(ops, history):
    """Apply ops to a virtual document.

    history: list of previously inserted sentence strings (across sessions),
    used by del_sentence/del_word/del_chunk when the current utterance has
    no text of its own. Returns (text_to_have_typed_now, history) where
    deletions of earlier text are represented by leading \x08 markers the
    caller converts to backspaces.
    """
    doc = ""
    backspaces = 0

    def delete_chars(n):
        nonlocal doc, backspaces
        if n <= len(doc):
            doc = doc[:len(doc) - n]
        else:
            backspaces += n - len(doc)
            doc = ""

    for op in ops:
        kind = op[0]
        if kind == "text":
            doc += (" " if doc and not doc.endswith((" ", "\n")) else "") + op[1]
        elif kind == "punct":
            doc = doc.rstrip(" ") + op[1]
        elif kind == "newline":
            doc = doc.rstrip(" ") + "\n"
        elif kind == "paragraph":
            doc = doc.rstrip(" ") + "\n\n"
        elif kind == "del_word":
            target = doc.rstrip()
            if target:
                cut = target.rfind(" ")
                delete_chars(len(doc) - (cut + 1 if cut >= 0 else 0))
            elif history:
                last = history[-1].rstrip()
                word = last.split()[-1] if last.split() else ""
                delete_chars(len(word) + (1 if len(last) > len(word) else 0))
                history[-1] = last[:len(last) - len(word)].rstrip()
                if not history[-1]:
                    history.pop()
        elif kind in ("del_sentence", "del_chunk"):
            if doc.strip():
                delete_chars(len(doc))
            elif history:
                delete_chars(len(history.pop()))
    return "\x08" * backspaces + doc, history


# ---------------------------------------------------------------------------
# Typing via Win32 SendInput KEYEVENTF_UNICODE (works in Edge/Notepad/Word)
# ---------------------------------------------------------------------------
class Typer:
    def __init__(self):
        self.ok = False
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes
                self.ctypes = ctypes

                class KEYBDINPUT(ctypes.Structure):
                    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

                class INPUT(ctypes.Structure):
                    class _U(ctypes.Union):
                        _fields_ = [("ki", KEYBDINPUT)]
                    _anonymous_ = ("u",)
                    _fields_ = [("type", wintypes.DWORD), ("u", _U)]

                self.INPUT, self.KEYBDINPUT = INPUT, KEYBDINPUT
                self.user32 = ctypes.windll.user32
                self.ok = True
            except Exception:
                self.ok = False

    def _send(self, events):
        # events: list of (vk, scan, flags)
        arr = (self.INPUT * len(events))()
        for idx, (vk, scan, flags) in enumerate(events):
            arr[idx].type = 1  # INPUT_KEYBOARD
            arr[idx].ki = self.KEYBDINPUT(vk, scan, flags, 0, None)
        sent = self.user32.SendInput(len(events), arr, self.ctypes.sizeof(self.INPUT))
        return sent == len(events)

    def type_text(self, text):
        if not text:
            return True
        if not self.ok:
            return self._paste(text)
        KEYEVENTF_KEYUP, KEYEVENTF_UNICODE = 0x0002, 0x0004
        events = []
        for ch in text:
            if ch == "\n":
                events += [(0x0D, 0, 0), (0x0D, 0, KEYEVENTF_KEYUP)]
                continue
            # UTF-16 code units (surrogate pairs for astral chars)
            data = ch.encode("utf-16-le")
            for k in range(0, len(data), 2):
                unit = data[k] | (data[k + 1] << 8)
                events += [(0, unit, KEYEVENTF_UNICODE),
                           (0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)]
        # Send in chunks so a long sentence can't overflow the input queue.
        for s in range(0, len(events), 200):
            if not self._send(events[s:s + 200]):
                return self._paste(text)
            time.sleep(0.01)
        return True

    def backspace(self, n):
        if n <= 0:
            return
        if not self.ok:
            ctrl = pynput_keyboard.Controller()
            for _ in range(n):
                ctrl.press(pynput_keyboard.Key.backspace)
                ctrl.release(pynput_keyboard.Key.backspace)
            return
        events = []
        for _ in range(n):
            events += [(0x08, 0, 0), (0x08, 0, 0x0002)]
        for s in range(0, len(events), 200):
            self._send(events[s:s + 200])
            time.sleep(0.01)

    @staticmethod
    def _paste(text):
        if pyperclip is None:
            return False
        try:
            pyperclip.copy(text)
            time.sleep(0.05)
            ctrl = pynput_keyboard.Controller()
            with ctrl.pressed(pynput_keyboard.Key.ctrl):
                ctrl.press("v"); ctrl.release("v")
            return True
        except Exception:
            return False


def wait_modifiers_released(timeout=2.0):
    """Don't type while Ctrl/Alt of the hotkey are still physically held."""
    if sys.platform != "win32":
        time.sleep(0.3); return
    try:
        import ctypes
        get = ctypes.windll.user32.GetAsyncKeyState
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not (get(0x11) & 0x8000 or get(0x12) & 0x8000):  # Ctrl, Alt
                return
            time.sleep(0.03)
    except Exception:
        time.sleep(0.3)


def beep(settings, kind):
    if not settings.get("beep", True) or winsound is None:
        return
    try:
        winsound.Beep({"start": 880, "stop": 660, "done": 990}[kind],
                      120 if kind != "done" else 90)
    except Exception:
        pass


def log_history(text):
    try:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(HISTORY_PATH, "a", encoding="utf-8") as fh:
            fh.write("[{}] {}\n".format(stamp, text))
    except Exception:
        pass


# ---------------------------------------------------------------------------
class DictationApp:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.active_model = None
        self.state = "idle"
        self.lock = threading.Lock()
        self.frames = []
        self.stream = None
        self.typer = Typer()
        self.typed = ""            # what is currently on screen from this session
        self.history = []          # inserted sentences, for delete commands
        self.stop_stream = threading.Event()
        self.indicator = Indicator(settings.get("visual_indicator", True))

    # -- model --------------------------------------------------------------
    @staticmethod
    def _cuda_available():
        try:
            import ctranslate2
            return ctranslate2.get_cuda_device_count() > 0
        except Exception:
            return False

    def load_model(self):
        if self.model is not None:
            return True
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            print("faster-whisper is not installed.")
            return False
        name = self.settings.get("model", EGYPTIAN_MODEL)
        device = str(self.settings.get("device", "auto")).lower()
        if device == "auto":
            device = "cuda" if self._cuda_available() else "cpu"
        compute = str(self.settings.get("compute_type", "auto")).lower()
        if compute == "auto":
            compute = "int8_float16" if device == "cuda" else "int8"
        attempts = [(name, device, compute)] + [
            f for f in FALLBACKS if f[0] != name]
        for m_name, m_dev, m_comp in attempts:
            try:
                print("Loading speech model '{}' on {} ({}) ...".format(m_name, m_dev, m_comp))
                print("(First run only: the model downloads from Hugging Face,")
                print(" about 1.6 GB. After that it works fully offline.)")
                self.model = WhisperModel(m_name, device=m_dev, compute_type=m_comp)
                self.active_model = m_name
                print("Model ready ({} on {}).".format(m_name, m_dev))
                return True
            except Exception as exc:
                print("Could not load '{}' on {}: {}".format(m_name, m_dev, exc))
        print("No model could be loaded. Check internet on first run, then retry.")
        return False

    # -- audio ----------------------------------------------------------------
    def _cb(self, indata, frames, time_info, status):
        self.frames.append(indata.copy())

    def _snapshot(self):
        if not self.frames:
            return None
        return np.concatenate(list(self.frames), axis=0).flatten().astype(np.float32)

    def start_recording(self):
        try:
            sd.check_input_settings(samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        except Exception as exc:
            print("No usable microphone found: {}".format(exc))
            print("Settings > Privacy & security > Microphone > allow access.")
            return False
        self.frames = []
        self.typed = ""
        try:
            self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                                         dtype="float32", callback=self._cb)
            self.stream.start()
        except Exception as exc:
            print("Could not start recording: {}".format(exc))
            self.stream = None
            return False
        return True

    def stop_recording(self):
        if self.stream is not None:
            try:
                self.stream.stop(); self.stream.close()
            except Exception:
                pass
            self.stream = None
        audio = self._snapshot()
        self.frames = []
        return audio

    # -- transcription ----------------------------------------------------------
    def _prompt(self):
        base = self.settings.get("initial_prompt") or ""
        vocab = load_vocab()
        if vocab:
            base = (base + " كلمات مهمة: " + "، ".join(vocab)).strip()
        return base or None

    def transcribe(self, audio, final=False):
        language = self.settings.get("language", "ar")
        if isinstance(language, str) and language.lower() == "auto":
            language = None
        segments, _ = self.model.transcribe(
            audio,
            language=language,
            beam_size=5 if final else 1,
            vad_filter=final,
            temperature=0,
            condition_on_previous_text=False,
            initial_prompt=self._prompt(),
            no_speech_threshold=0.6,
        )
        return "".join(s.text for s in segments).strip()

    def _apply_rendered(self, rendered):
        """Diff rendered text (may start with \\x08 markers) vs on-screen."""
        backspaces = len(rendered) - len(rendered.lstrip("\x08"))
        target = rendered[backspaces:]
        if backspaces:
            self.typer.backspace(backspaces)
            if self.history and backspaces:
                pass  # history already adjusted by render_ops
        current = self.typed
        prefix = 0
        for a, b in zip(current, target):
            if a != b:
                break
            prefix += 1
        if prefix < len(current):
            self.typer.backspace(len(current) - prefix)
        if prefix < len(target):
            self.typer.type_text(target[prefix:])
        self.typed = target

    def _render(self, raw_text, final):
        if self.settings.get("voice_commands", True):
            ops = parse_commands(raw_text)
        else:
            ops = [("text", raw_text)] if raw_text else []
        rendered, self.history = render_ops(ops, list(self.history))
        if final and rendered.strip("\x08"):
            body = rendered.lstrip("\x08")
            fixed = post_process(body, self.settings.get("auto_punctuation", True))
            rendered = rendered[:len(rendered) - len(body)] + fixed
        return rendered

    # -- streaming --------------------------------------------------------------
    def _stream_worker(self):
        last_len = 0
        while not self.stop_stream.is_set():
            time.sleep(1.1)
            if self.stop_stream.is_set():
                break
            audio = self._snapshot()
            if audio is None or len(audio) < SAMPLE_RATE or len(audio) == last_len:
                continue
            last_len = len(audio)
            try:
                raw = self.transcribe(audio, final=False)
            except Exception as exc:
                print("Streaming transcription hiccup: {}".format(exc))
                continue
            if not raw:
                continue
            # Hold back the last 4 words: they are the unstable tail and the
            # window where a voice command may still be forming.
            words = raw.split()
            stable = " ".join(words[:-4]) if len(words) > 4 else ""
            if stable:
                self._apply_rendered(self._render(stable, final=False))

    # -- toggle -------------------------------------------------------------------
    def toggle(self):
        with self.lock:
            if self.state == "idle":
                self.state = "recording"; starting = True
            elif self.state == "recording":
                self.state = "transcribing"; starting = False
            else:
                return
        if starting:
            if not self.load_model():
                with self.lock:
                    self.state = "idle"
                return
            wait_modifiers_released()
            if self.start_recording():
                self.indicator.set("#e53935")
                print("● recording… speak now, text appears live. "
                      "Press the shortcut again to finish.")
                beep(self.settings, "start")
                if self.settings.get("streaming", True):
                    self.stop_stream.clear()
                    threading.Thread(target=self._stream_worker, daemon=True).start()
            else:
                with self.lock:
                    self.state = "idle"
        else:
            beep(self.settings, "stop")
            self.stop_stream.set()
            audio = self.stop_recording()
            threading.Thread(target=self._finish, args=(audio,), daemon=True).start()

    def _finish(self, audio):
        try:
            time.sleep(0.2)  # let the streaming worker exit
            if audio is None or len(audio) < SAMPLE_RATE // 4:
                print("Nothing recorded — too short or silent.")
                return
            raw = self.transcribe(audio, final=True)
            if not raw:
                print("Nothing was recognized. Try again, closer to the mic.")
                return
            snippets = load_snippets()
            if raw.strip() in snippets:
                raw = snippets[raw.strip()]
            rendered = self._render(raw, final=True)
            self._apply_rendered(rendered)
            final_text = rendered.lstrip("\x08")
            if final_text.strip():
                self.history.append(final_text)
                log_history(final_text)
            self.indicator.set("#888888")
            beep(self.settings, "done")
            print("✓ done: {}".format(final_text or "(command executed)"))
        except Exception as exc:
            print("Something went wrong: {}".format(exc))
        finally:
            with self.lock:
                self.state = "idle"


SPECIAL_KEYS = {
    "ctrl": "<ctrl>", "control": "<ctrl>", "alt": "<alt>", "shift": "<shift>",
    "win": "<cmd>", "cmd": "<cmd>", "super": "<cmd>",
    "space": "<space>", "tab": "<tab>", "enter": "<enter>",
    "esc": "<esc>", "escape": "<esc>",
}
for _i in range(1, 13):
    SPECIAL_KEYS["f{}".format(_i)] = "<f{}>".format(_i)


def to_pynput_hotkey(hotkey_str):
    parts = []
    for token in hotkey_str.lower().split("+"):
        token = token.strip()
        if token:
            parts.append(SPECIAL_KEYS.get(token, token if len(token) == 1
                                          else "<{}>".format(token)))
    return "+".join(parts)


def start_tray(app, settings):
    """Optional tray icon; never break dictation if it fails."""
    try:
        import pystray
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (64, 64), (20, 90, 200))
        d = ImageDraw.Draw(img)
        d.ellipse((22, 10, 42, 38), fill=(255, 255, 255))
        d.rectangle((29, 38, 35, 52), fill=(255, 255, 255))
        menu = pystray.Menu(
            pystray.MenuItem("بدء / إيقاف الإملاء", lambda: app.toggle()),
            pystray.MenuItem("خروج", lambda icon: (icon.stop(), os._exit(0))),
        )
        icon = pystray.Icon("BolaDictation", img, "BolaDictation — Ctrl+Alt+D", menu)
        threading.Thread(target=icon.run, daemon=True).start()
    except Exception:
        pass



# ---------------------------------------------------------------------------
# Roadmap extras: visual indicator, clipboard history, autostart
# ---------------------------------------------------------------------------
class Indicator:
    """Small always-on-top dot: grey=ready, red=recording, amber=working."""
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.root = None
        self.canvas = None
        if enabled:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import tkinter as tk
            self.root = tk.Tk()
            self.root.overrideredirect(True)
            self.root.attributes("-topmost", True)
            self.root.attributes("-alpha", 0.9)
            w = self.root.winfo_screenwidth()
            self.root.geometry("26x26+{}+{}".format(w - 46, 20))
            self.canvas = tk.Canvas(self.root, width=26, height=26,
                                    highlightthickness=0, bg="#222222")
            self.canvas.pack()
            self._dot = self.canvas.create_oval(5, 5, 21, 21, fill="#888888")
            self.root.mainloop()
        except Exception:
            self.root = None

    def set(self, color):
        if self.root is not None and self.canvas is not None:
            try:
                self.root.after(0, lambda: self.canvas.itemconfig(self._dot, fill=color))
            except Exception:
                pass


class ClipboardHistory:
    """Watches the clipboard, keeps last 50 texts, pinned ones persist.
    Ctrl+Alt+V opens a picker; click an item to type it."""
    def __init__(self, app):
        self.app = app
        self.items = []
        self.pinned = []
        self._load_pinned()
        threading.Thread(target=self._watch, daemon=True).start()

    def _pinned_path(self):
        return APP_DIR / "pinned_clipboard.json"

    def _load_pinned(self):
        try:
            if self._pinned_path().exists():
                self.pinned = json.loads(self._pinned_path().read_text(encoding="utf-8"))
        except Exception:
            self.pinned = []

    def _save_pinned(self):
        try:
            self._pinned_path().write_text(json.dumps(self.pinned, ensure_ascii=False),
                                           encoding="utf-8")
        except Exception:
            pass

    def _watch(self):
        last = None
        while True:
            time.sleep(0.8)
            if pyperclip is None:
                return
            try:
                cur = pyperclip.paste()
            except Exception:
                continue
            if cur and cur != last:
                last = cur
                if cur in self.items:
                    self.items.remove(cur)
                self.items.insert(0, cur)
                self.items = self.items[:50]

    def show_picker(self):
        threading.Thread(target=self._picker, daemon=True).start()

    def _picker(self):
        try:
            import tkinter as tk
            root = tk.Tk()
            root.title("الحافظة وكلامك اللي فات — دوس على أي عنصر عشان يتلصق")
            root.attributes("-topmost", True)
            root.geometry("520x480")
            dictated = []
            try:
                if HISTORY_PATH.exists():
                    for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines()[-40:]:
                        text = line.split("] ", 1)[-1].strip()
                        if text:
                            dictated.append(text)
                    dictated.reverse()
            except Exception:
                pass
            entries = [("📌 " + p, p, True) for p in self.pinned] + \
                      [(t, t, False) for t in self.items if t not in self.pinned] + \
                      [("🎤 " + t, t, False) for t in dictated
                       if t not in self.pinned and t not in self.items]
            if not entries:
                tk.Label(root, text="الحافظة فاضية لسه").pack(pady=20)
            for label, text, is_pinned in entries[:40]:
                row = tk.Frame(root); row.pack(fill="x")
                btn = tk.Button(row, text=label[:70].replace("\n", " "),
                                anchor="w", relief="flat",
                                command=lambda t=text, r=root: (r.destroy(),
                                                                 self.app.typer.type_text(t)))
                btn.pack(side="left", fill="x", expand=True)
                pin = tk.Button(row, text="📌" if not is_pinned else "✖", width=3,
                                command=lambda t=text, p=is_pinned, r=root:
                                (self._toggle_pin(t, p), r.destroy(), self.show_picker()))
                pin.pack(side="right")
            root.mainloop()
        except Exception as exc:
            print("Clipboard picker failed: {}".format(exc))

    def _toggle_pin(self, text, is_pinned):
        if is_pinned:
            self.pinned = [p for p in self.pinned if p != text]
        elif text not in self.pinned:
            self.pinned.insert(0, text)
        self._save_pinned()


def set_autostart(enabled):
    """Windows Run-key autostart (current user only)."""
    if sys.platform != "win32":
        return
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                             r"Software\Microsoft\Windows\CurrentVersion\Run",
                             0, winreg.KEY_SET_VALUE)
        if enabled:
            target = sys.executable if getattr(sys, "frozen", False) else \
                '"{}" "{}"'.format(sys.executable, Path(__file__).resolve())
            winreg.SetValueEx(key, "BolaDictation", 0, winreg.REG_SZ,
                              '"{}"'.format(target) if getattr(sys, "frozen", False) else target)
        else:
            try:
                winreg.DeleteValue(key, "BolaDictation")
            except FileNotFoundError:
                pass
        winreg.CloseKey(key)
    except Exception as exc:
        print("Autostart change failed: {}".format(exc))


def hold_to_talk_listener(app, hotkey_str):
    """Hold Ctrl+Alt+D to record, release to finish (settings opt-in)."""
    keys_down = set()
    combo = {k.strip() for k in hotkey_str.lower().split("+")}

    def name(key):
        try:
            return key.char.lower()
        except Exception:
            n = str(key).replace("Key.", "")
            return {"ctrl_l": "ctrl", "ctrl_r": "ctrl",
                    "alt_l": "alt", "alt_r": "alt"}.get(n, n)

    def on_press(key):
        keys_down.add(name(key))
        if combo <= keys_down and app.state == "idle":
            app.toggle()

    def on_release(key):
        if name(key) in combo and app.state == "recording":
            app.toggle()
        keys_down.discard(name(key))

    listener = pynput_keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    return listener


def main():
    settings = load_settings()
    app = DictationApp(settings)
    hotkey_str = str(settings.get("hotkey", "ctrl+alt+d"))
    print("=" * 60)
    print(" BolaDictation v2 — Egyptian Arabic, local & free")
    print(" Model: {}".format(settings.get("model")))
    print(" Shortcut: {}  (press, speak, press again)".format(
        hotkey_str.upper().replace("+", " + ")))
    print(" Text appears live while you speak, in any app.")
    print(" Voice commands: امسح الجملة الأخيرة | امسح آخر كلمة | سطر جديد")
    print("                 نقطة | فاصلة | علامة استفهام | علامة تعجب | همزة")
    print(" Close this window or press Ctrl+C here to quit.")
    print("=" * 60)
    app.load_model()
    start_tray(app, settings)
    if settings.get("autostart"):
        set_autostart(True)
    bindings = {}
    if not settings.get("hold_to_talk"):
        bindings[to_pynput_hotkey(hotkey_str)] = app.toggle
    else:
        hold_to_talk_listener(app, hotkey_str)
        print("Hold-to-talk ON: hold {} while speaking.".format(hotkey_str.upper()))
    if settings.get("clipboard_history", True) and pyperclip is not None:
        history = ClipboardHistory(app)
        bindings["<ctrl>+<alt>+v"] = history.show_picker
        print("Clipboard history: Ctrl+Alt+V")
    hotkeys = pynput_keyboard.GlobalHotKeys(bindings)
    hotkeys.start()
    print("Ready. Waiting for the shortcut…")
    try:
        hotkeys.join()
    except KeyboardInterrupt:
        print("\nBye.")
    finally:
        try:
            hotkeys.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
