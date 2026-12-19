"""
BolaBoard v3 — free, fully local Egyptian-Arabic dictation for Windows.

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

Run:  BolaBoard.exe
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
LOG_PATH = APP_DIR / "bolaboard.log"
DIAG = {"hotkey_registered": "unknown", "hotkey_method": "-", "last_hotkey": "never",
        "last_error": "-", "model": "-", "device": "-", "mic": "-"}
def log(msg):
    line = "[{}] {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as fh: fh.write(line+"\n")
    except Exception: pass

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
        self.last_send = "-"
        self.last_typed = "-"
        self.last_method = "-"
        self.last_foreground = "-"
        # Focus fix (v3.0.2): SendInput types into the FOREGROUND window.
        # BolaBoard's own GUI/diagnostics window kept becoming foreground,
        # so dictation was typed into BolaBoard itself (invisible) instead
        # of Edge/Notepad/Word. We capture the target window when recording
        # starts and restore it to foreground before every insert.
        self.target_hwnd = None
        self.target_title = "-"
        self.last_external_hwnd = None
        self.last_focus_restore = "-"
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes
                self.ctypes = ctypes

                class KEYBDINPUT(ctypes.Structure):
                    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

                class MOUSEINPUT(ctypes.Structure):
                    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                                ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                                ("time", wintypes.DWORD),
                                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

                class HARDWAREINPUT(ctypes.Structure):
                    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD),
                                ("wParamH", wintypes.WORD)]

                class INPUT(ctypes.Structure):
                    # Union MUST include MOUSEINPUT (largest member): without it
                    # sizeof(INPUT)=32 instead of 40 on 64-bit and SendInput
                    # silently inserts 0 events (the v3.0.0 no-typing bug).
                    class _U(ctypes.Union):
                        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT),
                                    ("hi", HARDWAREINPUT)]
                    _anonymous_ = ("u",)
                    _fields_ = [("type", wintypes.DWORD), ("u", _U)]

                self.INPUT, self.KEYBDINPUT = INPUT, KEYBDINPUT
                self.user32 = ctypes.windll.user32
                self.kernel32 = ctypes.windll.kernel32
                self.own_pid = os.getpid()
                self.ok = True
                # Track the last NON-BolaBoard foreground window, so even
                # pressing the GUI button (which makes our window
                # foreground) still types into the app Bola was using.
                threading.Thread(target=self._watch_foreground, daemon=True).start()
            except Exception:
                self.ok = False

    # -- target-window focus handling --------------------------------------
    def _window_pid(self, hwnd):
        pid = self.ctypes.c_ulong(0)
        self.user32.GetWindowThreadProcessId(hwnd, self.ctypes.byref(pid))
        return pid.value

    def _title_of(self, hwnd):
        try:
            buf = self.ctypes.create_unicode_buffer(256)
            self.user32.GetWindowTextW(hwnd, buf, 256)
            return buf.value or "(no title)"
        except Exception:
            return "?"

    def _watch_foreground(self):
        while True:
            try:
                hwnd = self.user32.GetForegroundWindow()
                if hwnd and self._window_pid(hwnd) != self.own_pid:
                    self.last_external_hwnd = hwnd
            except Exception:
                pass
            time.sleep(0.3)

    def capture_target(self):
        """Remember which app to type into. Called at recording start."""
        if not self.ok:
            return None
        try:
            hwnd = self.user32.GetForegroundWindow()
            if hwnd and self._window_pid(hwnd) != self.own_pid:
                self.target_hwnd = hwnd
                self.last_external_hwnd = hwnd
            elif self.last_external_hwnd and self.user32.IsWindow(self.last_external_hwnd):
                # Our own GUI is foreground (button click): type into the
                # last real app Bola was in.
                self.target_hwnd = self.last_external_hwnd
            else:
                self.target_hwnd = None
            self.target_title = self._title_of(self.target_hwnd) if self.target_hwnd else "(none — click in the target app first)"
            log("target window captured: {!r} hwnd={}".format(self.target_title, self.target_hwnd))
            return self.target_hwnd
        except Exception as exc:
            log("capture_target failed: {}".format(exc))
            return None

    def ensure_target_foreground(self):
        """Bring the captured target back to foreground before typing."""
        if not self.ok or not self.target_hwnd:
            return False
        try:
            if not self.user32.IsWindow(self.target_hwnd):
                self.last_focus_restore = "target window closed"
                log("focus restore: " + self.last_focus_restore)
                return False
            if self.user32.GetForegroundWindow() == self.target_hwnd:
                self.last_focus_restore = "already foreground"
                return True
            # SetForegroundWindow is restricted; AttachThreadInput to the
            # foreground thread lifts the restriction.
            fg = self.user32.GetForegroundWindow()
            fg_thread = self.user32.GetWindowThreadProcessId(fg, None)
            my_thread = self.kernel32.GetCurrentThreadId()
            attached = False
            if fg_thread and fg_thread != my_thread:
                attached = bool(self.user32.AttachThreadInput(my_thread, fg_thread, True))
            try:
                self.user32.BringWindowToTop(self.target_hwnd)
                self.user32.SetForegroundWindow(self.target_hwnd)
            finally:
                if attached:
                    self.user32.AttachThreadInput(my_thread, fg_thread, False)
            time.sleep(0.08)
            ok = self.user32.GetForegroundWindow() == self.target_hwnd
            self.last_focus_restore = "restored OK" if ok else "FAILED (foreground is {!r})".format(self._foreground_title())
            log("focus restore to {!r}: {}".format(self.target_title, self.last_focus_restore))
            return ok
        except Exception as exc:
            self.last_focus_restore = "exception: {}".format(exc)
            log("focus restore exception: {}".format(exc))
            return False

    def _send(self, events):
        # events: list of (vk, scan, flags)
        arr = (self.INPUT * len(events))()
        for idx, (vk, scan, flags) in enumerate(events):
            arr[idx].type = 1  # INPUT_KEYBOARD
            arr[idx].ki = self.KEYBDINPUT(vk, scan, flags, 0, None)
        self.user32.SendInput.restype = self.ctypes.c_uint
        sent = self.user32.SendInput(len(events), arr, self.ctypes.sizeof(self.INPUT))
        if sent != len(events):
            err = self.ctypes.windll.kernel32.GetLastError()
            self.last_send = "SendInput inserted {}/{} events, error {}".format(sent, len(events), err)
            log("TYPING FAIL: " + self.last_send)
            DIAG["last_error"] = self.last_send
            return False
        self.last_send = "SendInput OK ({}/{} events)".format(sent, len(events))
        return True

    def _foreground_title(self):
        try:
            hwnd = self.user32.GetForegroundWindow()
            buf = self.ctypes.create_unicode_buffer(256)
            self.user32.GetWindowTextW(hwnd, buf, 256)
            return buf.value or "(no title)"
        except Exception:
            return "?"

    def type_text(self, text):
        if not text:
            return True
        self.last_typed = text[:80]
        if self.ok:
            self.ensure_target_foreground()
            self.last_foreground = self._foreground_title()
        log("typing {!r} into foreground: {}".format(text[:60], self.last_foreground))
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
                log("SendInput failed, falling back to clipboard Ctrl+V")
                return self._paste(text)
            time.sleep(0.01)
        self.last_method = "SendInput unicode"
        return True

    def backspace(self, n):
        if n <= 0:
            return
        if self.ok:
            self.ensure_target_foreground()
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

    def _paste(self, text):
        if pyperclip is None:
            return False
        try:
            pyperclip.copy(text)
            time.sleep(0.08)
            if self.ok:
                # Ctrl+V by virtual-key code: works with Arabic keyboard layout
                # (pynput press("v") types the layout character instead).
                ok = self._send([(0x11, 0, 0), (0x56, 0, 0),
                                 (0x56, 0, 0x0002), (0x11, 0, 0x0002)])
            else:
                ctrl = pynput_keyboard.Controller()
                with ctrl.pressed(pynput_keyboard.Key.ctrl):
                    ctrl.press("v"); ctrl.release("v")
                ok = True
            self.last_method = "clipboard Ctrl+V" if ok else "paste FAILED"
            log("paste fallback result: {}".format(self.last_method))
            return ok
        except Exception as exc:
            log("paste fallback exception: {}".format(exc))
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
    if not settings.get("beep", True):
        return
    tones = {"start": [(880, 140), (1320, 180)],   # rising = recording started
             "stop": [(1320, 120), (660, 200)],    # falling = stopped
             "done": [(990, 120)],
             "error": [(440, 250), (440, 250)]}
    def _play():
        try:
            if winsound is not None:
                for freq, dur in tones.get(kind, [(880, 150)]):
                    winsound.Beep(freq, dur)
            else:
                import ctypes
                ctypes.windll.user32.MessageBeep(0x40)
            log("beep played: {}".format(kind))
        except Exception as exc:
            log("beep failed ({}): {}".format(kind, exc))
    threading.Thread(target=_play, daemon=True).start()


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
        self.indicator = None
        self.on_status = lambda text, color='#888888': None

    # -- model --------------------------------------------------------------
    @staticmethod
    def _cuda_available():
        try:
            import ctranslate2
            return ctranslate2.get_cuda_device_count() > 0
        except Exception:
            return False

    def load_model(self, progress_cb=None):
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
                if "/" in m_name:
                    try:
                        from huggingface_hub import snapshot_download
                        from tqdm.auto import tqdm as _tqdm
                        class _Progress(_tqdm):
                            def update(self, n=1):
                                super().update(n)
                                if progress_cb and self.total:
                                    progress_cb(min(100, int(self.n*100/self.total)))
                        snapshot_download(m_name, tqdm_class=_Progress)
                    except Exception as dl_exc:
                        log("model pre-download note: {}".format(dl_exc))
                self.model = WhisperModel(m_name, device=m_dev, compute_type=m_comp)
                self.active_model = m_name
                DIAG["model"]=m_name; DIAG["device"]=m_dev; log("Model ready ({} on {})".format(m_name, m_dev))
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
            # Capture the app Bola is dictating into BEFORE anything of
            # ours can take focus; reset on-screen diff state per session
            # (stale `typed` made later sessions diff against old text
            # and silently type nothing).
            self.typer.capture_target()
            self.typed = ""
            beep(self.settings, "start")
            if not self.load_model():
                with self.lock:
                    self.state = "idle"
                return
            wait_modifiers_released()
            if self.start_recording():
                
                log("recording started"); self.on_status("● بيسجل… اتكلم، ودوس الاختصار تاني لما تخلص", "#e53935")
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
            self.on_status("جاهز — دوس Ctrl+Alt+D واتكلم", "#2e7d32")
            beep(self.settings, "done")
            log("done: {}".format(final_text or "(command executed)"))
        except Exception as exc:
            print("Something went wrong: {}".format(exc))
            beep(self.settings, "error")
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


def start_tray(app, settings, gui=None):
    """Optional tray icon; never break dictation if it fails."""
    try:
        import pystray
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (64, 64), (20, 90, 200))
        d = ImageDraw.Draw(img)
        d.ellipse((22, 10, 42, 38), fill=(255, 255, 255))
        d.rectangle((29, 38, 35, 52), fill=(255, 255, 255))
        menu = pystray.Menu(
            pystray.MenuItem("فتح BolaBoard", lambda: gui and gui.root.after(0, gui.root.deiconify)),
            pystray.MenuItem("بدء / إيقاف الإملاء", lambda: app.toggle()),
            pystray.MenuItem("خروج", lambda icon: (icon.stop(), os._exit(0))),
        )
        icon = pystray.Icon("BolaBoard", img, "BolaBoard — Ctrl+Alt+D", menu)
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
            self._no_activate()
            self.root.mainloop()
        except Exception:
            self.root = None

    def _no_activate(self):
        """WS_EX_NOACTIVATE: the dot must never steal keyboard focus."""
        if sys.platform != "win32":
            return
        try:
            import ctypes
            self.root.update_idletasks()
            user32 = ctypes.windll.user32
            hwnd = user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            GWL_EXSTYLE, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW = -20, 0x08000000, 0x00000080
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE,
                                  style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
            # SWP_NOMOVE|SWP_NOSIZE|SWP_NOACTIVATE
            user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0002 | 0x0001 | 0x0010)
            log("indicator set WS_EX_NOACTIVATE")
        except Exception as exc:
            log("indicator no-activate failed: {}".format(exc))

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
        root = getattr(self, "gui_root", None)
        if root is not None:
            try:
                root.after(0, self._picker); return
            except Exception:
                pass
        threading.Thread(target=self._picker, daemon=True).start()

    def _picker(self):
        # Remember the app behind the picker so inserting returns there.
        self.app.typer.capture_target()
        try:
            import tkinter as tk
            parent = getattr(self, "gui_root", None)
            root = tk.Toplevel(parent) if parent is not None else tk.Tk()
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
            if parent is None:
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
            winreg.SetValueEx(key, "BolaBoard", 0, winreg.REG_SZ,
                              '"{}"'.format(target) if getattr(sys, "frozen", False) else target)
        else:
            try:
                winreg.DeleteValue(key, "BolaBoard")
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


# ---------------------------------------------------------------------------
# Win32 RegisterHotKey — layout-independent (pynput matches the typed
# character, so Ctrl+Alt+D silently dies when the keyboard is in Arabic;
# RegisterHotKey uses virtual-key codes and works in any language).
# ---------------------------------------------------------------------------
VK_MAP = {chr(c): c - 32 for c in range(ord('a'), ord('z') + 1)}
VK_MAP.update({str(i): 0x30 + i for i in range(10)})
VK_MAP.update({"f{}".format(i): 0x70 + i - 1 for i in range(1, 13)})
VK_MAP.update({"space": 0x20, "tab": 0x09, "enter": 0x0D, "esc": 0x1B})
MOD_MAP = {"ctrl": 0x0002, "control": 0x0002, "alt": 0x0001,
           "shift": 0x0004, "win": 0x0008, "cmd": 0x0008}

def parse_hotkey(hotkey_str):
    mods, vk = 0, None
    for token in hotkey_str.lower().split("+"):
        token = token.strip()
        if token in MOD_MAP:
            mods |= MOD_MAP[token]
        elif token in VK_MAP:
            vk = VK_MAP[token]
    return mods, vk

class Win32Hotkeys:
    """RegisterHotKey + GetMessage loop on its own thread."""
    def __init__(self, bindings):
        # bindings: {hotkey_str: callback}
        self.bindings = bindings
        self.ok = False
        self.thread = None

    def start(self):
        if sys.platform != "win32":
            return False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        time.sleep(0.4)
        return self.ok

    def _run(self):
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        callbacks = {}
        for idx, (hotkey_str, cb) in enumerate(self.bindings.items(), start=1):
            mods, vk = parse_hotkey(hotkey_str)
            if vk is None:
                log("hotkey parse failed: {}".format(hotkey_str)); continue
            if user32.RegisterHotKey(None, idx, mods | 0x4000, vk):  # MOD_NOREPEAT
                callbacks[idx] = (hotkey_str, cb)
                log("RegisterHotKey OK: {} (id={})".format(hotkey_str, idx))
            else:
                err = ctypes.get_last_error()
                DIAG["last_error"] = "RegisterHotKey {} failed, Win32 error {}".format(hotkey_str, err)
                log(DIAG["last_error"] + " (1409 = already taken by another app)")
        self.ok = bool(callbacks)
        DIAG["hotkey_registered"] = "OK" if self.ok else "FAILED"
        DIAG["hotkey_method"] = "Win32 RegisterHotKey"
        if not callbacks:
            return
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312:  # WM_HOTKEY
                hotkey_str, cb = callbacks.get(msg.wParam, (None, None))
                if cb:
                    DIAG["last_hotkey"] = datetime.now().strftime("%H:%M:%S")
                    log("hotkey pressed: {}".format(hotkey_str))
                    threading.Thread(target=cb, daemon=True).start()

def start_hotkeys(bindings):
    """Win32 first; pynput only as fallback."""
    win = Win32Hotkeys(bindings)
    if win.start():
        return win
    log("RegisterHotKey unavailable/failed — falling back to pynput")
    DIAG["hotkey_method"] = "pynput fallback"
    try:
        hk = pynput_keyboard.GlobalHotKeys(
            {to_pynput_hotkey(k): v for k, v in bindings.items()})
        hk.start()
        DIAG["hotkey_registered"] = "OK (pynput)"
        return hk
    except Exception as exc:
        DIAG["hotkey_registered"] = "FAILED"
        DIAG["last_error"] = str(exc)
        log("pynput hotkeys failed: {}".format(exc))
        return None

# ---------------------------------------------------------------------------
# GUI — one Tk root on the main thread
# ---------------------------------------------------------------------------
class BolaBoardGUI:
    def __init__(self, app, settings, history):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.app, self.settings, self.history = app, settings, history
        self.root = tk.Tk()
        self.root.title("BolaBoard — إملاء مصري")
        self.root.geometry("460x430")
        self.root.attributes("-topmost", False)
        tk.Label(self.root, text="BolaBoard", font=("Segoe UI", 20, "bold")).pack(pady=(14, 2))
        tk.Label(self.root, text="دوس Ctrl+Alt+D في أي برنامج واتكلم مصري").pack()
        self.dot = tk.Canvas(self.root, width=26, height=26, highlightthickness=0)
        self.dot.pack(pady=8)
        self._dot_id = self.dot.create_oval(4, 4, 22, 22, fill="#f9a825")
        self.status = tk.Label(self.root, text="بيحمّل الموديل…", wraplength=420)
        self.status.pack(pady=4)
        self.progress = ttk.Progressbar(self.root, length=380, maximum=100)
        self.progress.pack(pady=6)
        self.toggle_btn = tk.Button(self.root, text="🎤 بدء / إيقاف الإملاء",
                                    font=("Segoe UI", 13, "bold"), height=2,
                                    command=self.app.toggle)
        self.toggle_btn.pack(fill="x", padx=30, pady=8)
        row = tk.Frame(self.root); row.pack(pady=4)
        tk.Button(row, text="📋 الحافظة وكلامي اللي فات",
                  command=lambda: self.history and self.history.show_picker()).pack(side="left", padx=4)
        tk.Button(row, text="🩺 تشخيص", command=self.show_diagnostics).pack(side="left", padx=4)
        tk.Label(self.root, text="أوامر صوتية: امسح الجملة الأخيرة • نقطة • فاصلة • سطر جديد",
                 wraplength=420, fg="#555555").pack(pady=8)
        app.on_status = self.set_status
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _close(self):
        self.root.withdraw()  # keep running in tray; exit from tray menu

    def set_status(self, text, color="#888888"):
        def apply():
            self.status.config(text=text)
            self.dot.itemconfig(self._dot_id, fill=color)
        try:
            self.root.after(0, apply)
        except Exception:
            pass

    def set_progress(self, pct):
        try:
            self.root.after(0, lambda: self.progress.config(value=pct))
        except Exception:
            pass

    def diagnostics_text(self):
        mic = "-"
        try:
            dev = sd.query_devices(kind="input")
            mic = dev["name"]
        except Exception as exc:
            mic = "error: {}".format(exc)
        DIAG["mic"] = mic
        lines = [
            "BolaBoard diagnostics — {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            "hotkey: {} via {}".format(DIAG["hotkey_registered"], DIAG["hotkey_method"]),
            "last hotkey press: {}".format(DIAG["last_hotkey"]),
            "model: {} on {}".format(DIAG["model"], DIAG["device"]),
            "microphone: {}".format(mic),
            "app state: {}".format(self.app.state),
            "last typed text: {}".format(self.app.typer.last_typed),
            "typing method: {}".format(self.app.typer.last_method),
            "SendInput result: {}".format(self.app.typer.last_send),
            "foreground window at typing: {}".format(self.app.typer.last_foreground),
            "target window: {}".format(self.app.typer.target_title),
            "focus restore: {}".format(self.app.typer.last_focus_restore),
            "last error: {}".format(DIAG["last_error"]),
            "log file: {}".format(LOG_PATH),
            "frozen exe: {}".format(bool(getattr(sys, "frozen", False))),
        ]
        return "\n".join(lines)

    def show_diagnostics(self):
        tk = self.tk
        win = tk.Toplevel(self.root)
        win.title("تشخيص BolaBoard")
        win.geometry("520x420")
        win.attributes("-topmost", True)
        text = tk.Text(win, height=14, wrap="word")
        text.pack(fill="both", expand=True, padx=8, pady=8)
        text.insert("1.0", self.diagnostics_text())
        text.config(state="disabled")
        row = tk.Frame(win); row.pack(pady=6)
        def copy_diag():
            self.root.clipboard_clear()
            self.root.clipboard_append(self.diagnostics_text())
            self.set_status("اتنسخ التشخيص — الصقه في الشات", "#2e7d32")
        def mic_test():
            try:
                rec = sd.rec(int(2 * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                             channels=1, dtype="float32")
                sd.wait()
                level = float(abs(rec).max()) if len(rec) else 0.0
                msg = "مستوى المايك: {:.0%} {}".format(level, "تمام ✅" if level > 0.02 else "ضعيف/صامت ⚠️ اتكلم أقرب للمايك")
            except Exception as exc:
                msg = "المايك فشل: {}".format(exc)
            log(msg); self.set_status(msg, "#1565c0")
        def typing_test():
            self.set_status("اختبار الكتابة بعد 3 ثواني — دوس في أي مكان للكتابة", "#1565c0")
            def run():
                time.sleep(3)
                # Capture AFTER the countdown: wherever Bola clicked is the
                # target. If he didn't click away, capture falls back to
                # the last real app and typing restores it to foreground.
                self.app.typer.capture_target()
                ok = self.app.typer.type_text("اختبار كتابة من BolaBoard — تمام ✅")
                msg = "اختبار الكتابة: {} | {} | {}".format(
                    "نجح ✅" if ok else "فشل ❌", self.app.typer.last_method,
                    self.app.typer.last_send)
                log(msg); self.set_status(msg, "#2e7d32" if ok else "#c62828")
            threading.Thread(target=run, daemon=True).start()
        tk.Button(row, text="نسخ التشخيص", command=copy_diag).pack(side="left", padx=4)
        tk.Button(row, text="🎤 اختبار المايك (ثانيتين)", command=lambda: threading.Thread(target=mic_test, daemon=True).start()).pack(side="left", padx=4)
        tk.Button(row, text="⌨ اختبار الكتابة", command=typing_test).pack(side="left", padx=4)

    def run(self):
        self.root.mainloop()

def main():
    settings = load_settings()
    app = DictationApp(settings)
    hotkey_str = str(settings.get("hotkey", "ctrl+alt+d"))
    log("BolaBoard v3 starting; hotkey={}".format(hotkey_str))
    history = ClipboardHistory(app) if settings.get("clipboard_history", True) and pyperclip is not None else None
    gui = BolaBoardGUI(app, settings, history)
    if history is not None:
        history.gui_root = gui.root
    start_tray(app, settings, gui)
    if settings.get("autostart"):
        set_autostart(True)
    bindings = {hotkey_str: app.toggle}
    if history is not None:
        bindings["ctrl+alt+v"] = history.show_picker
    if settings.get("hold_to_talk"):
        hold_to_talk_listener(app, hotkey_str)
    start_hotkeys(bindings)
    def load():
        gui.set_status("بيحمّل الموديل… أول مرة بس بيتحمل حوالي 1.6 جيجا", "#f9a825")
        if app.load_model(progress_cb=gui.set_progress):
            gui.set_progress(100)
            gui.set_status("جاهز ✅ دوس Ctrl+Alt+D في أي برنامج واتكلم", "#2e7d32")
        else:
            gui.set_status("الموديل ما اتحملش — افتح التشخيص", "#e53935")
    threading.Thread(target=load, daemon=True).start()
    gui.run()

if __name__ == "__main__":
    main()
