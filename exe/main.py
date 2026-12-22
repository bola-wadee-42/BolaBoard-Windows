"""
BolaBoard Simple — Egyptian Arabic dictation, CMD/Python version.
Ctrl+Alt+D: speak, Ctrl+Alt+D again: text is inserted.
No GUI, no live streaming, no floating dot. Based on the proven v1 flow.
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
    "device": "auto",
    "compute_type": "auto",
    "beep": True,
    "voice_commands": True,
    "beam_size": 2,
    "accuracy_mode": "accuracy",  # "accuracy" (دقة) or "speed" (سرعة)
    "hold_to_talk": False,
    "autostart": False,
    "start_hidden": True,
    "clipboard_hotkey": "ctrl+alt+v",
    "cleanup_fillers": True,
    "live_typing": False,  # opt-in: ON was heavy/noisy on Bola laptop
    "edit_hotkey": "ctrl+alt+e",
    "ollama_url": "http://localhost:11434",
    "ollama_model": "",
    "assistant_hotkey": "ctrl+alt+a",
    "assistant_tts": False,       # speak the assistant answer aloud
    "llm_cleanup": False,         # optional Qwen punctuation/cleanup pass
    "settings_version": 570,
    "initial_prompt": "كلام باللهجة المصرية العامية زي ما بنتكلم في مصر، وممكن يكون فيه كلمات إنجليزي في النص. كلمات بتتقال كتير: BolaBoard، منظومة التمام، الموقف اليومي، مأمورية، مأمورية ثابتة، نبطشية، راحة، عارضة، سنوي، ملحق، تمام، AltStore، LiveContainer، واتوسي، آيفون، لابتوب.",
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
    from cleanup import apply_corrections, clean_fillers, preprocess_audio
except Exception:
    def clean_fillers(t):
        return t
    def apply_corrections(t, c):
        return t
    def preprocess_audio(a, sample_rate=16000):
        return a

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
                # v5.4 migration: live typing becomes default ON once,
                # even if an old settings.json said false. Bola can turn
                # it off again in the window and it will stay off.
                if int(user.get("settings_version", 0) or 0) < 560:
                    # v5.6: Bola asked to remove hold-to-talk, live typing,
                    # assistant voice and Qwen cleanup from the window.
                    # Force them OFF once; code stays dormant, UI hides them.
                    for k in ("live_typing", "hold_to_talk",
                              "assistant_tts", "llm_cleanup"):
                        settings[k] = False
                    settings["settings_version"] = 560
        except Exception as exc:
            print("Warning: could not read settings.json ({}). Using defaults.".format(exc))
    return settings


def save_settings(settings):
    try:
        SETTINGS_PATH.write_text(json.dumps(settings, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass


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


def load_corrections():
    """corrections.json: {"wrong as heard": "right"} — Bola's own fixes,
    applied after transcription and fed back into the prompt."""
    try:
        p = APP_DIR / "corrections.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k).strip(): str(v).strip()
                        for k, v in data.items() if str(k).strip()}
    except Exception:
        pass
    return {}


def save_corrections(corrections):
    try:
        (APP_DIR / "corrections.json").write_text(
            json.dumps(corrections, ensure_ascii=False, indent=1),
            encoding="utf-8")
        return True
    except Exception:
        return False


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
                # v5.7.1: delete only the LAST sentence of this
                # dictation, never the whole document. No punctuation
                # in a long doc: cap at the last 20 words.
                body = doc.rstrip()
                cut = max(body.rfind(c) for c in ".؟!…\n")
                if cut >= 0:
                    delete_chars(len(doc) - (cut + 1))
                elif len(body.split()) > 20:
                    keep = " ".join(body.split()[:-20])
                    delete_chars(len(doc) - len(keep))
                else:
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

    def send_ctrl_key(self, vk):
        """Ctrl+<vk> by virtual-key code (Arabic-layout proof)."""
        if self.ok:
            return self._send([(0x11, 0, 0), (vk, 0, 0),
                               (vk, 0, 0x0002), (0x11, 0, 0x0002)])
        return False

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


HISTORY_ENTRIES = []  # [{text, time, kind}] newest first, in-memory + file
PINNED_PATH = APP_DIR / "pinned.json"
CLIP_ENTRIES = []

def log_history(text):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    HISTORY_ENTRIES.insert(0, {"text": text, "time": stamp, "kind": "dictation"})
    del HISTORY_ENTRIES[200:]
    try:
        with open(HISTORY_PATH, "a", encoding="utf-8") as fh:
            fh.write("[{}] {}\n".format(stamp, text))
    except Exception:
        pass

def load_pinned():
    try:
        if PINNED_PATH.exists():
            data = json.loads(PINNED_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x) for x in data]
    except Exception:
        pass
    return []

def save_pinned(items):
    try:
        PINNED_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass

def load_history_file():
    try:
        if HISTORY_PATH.exists():
            for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines()[-200:]:
                m = re.match(r"\[(.*?)\] (.*)", line)
                if m:
                    HISTORY_ENTRIES.insert(0, {"text": m.group(2), "time": m.group(1), "kind": "dictation"})
    except Exception:
        pass

def clipboard_watcher():
    """Watch system clipboard; keep recent copied texts for the page."""
    last = None
    while True:
        try:
            if pyperclip is not None:
                cur = pyperclip.paste()
                if cur and cur != last and cur.strip():
                    last = cur
                    if not CLIP_ENTRIES or CLIP_ENTRIES[0]["text"] != cur:
                        CLIP_ENTRIES.insert(0, {"text": cur, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "kind": "clipboard"})
                        del CLIP_ENTRIES[100:]
                        if UI is not None:
                            UI.refresh_soon()
        except Exception:
            pass
        time.sleep(1.0)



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
BUILTIN_HOTWORDS = ["BolaBoard", "منظومة التمام", "الموقف اليومي",
                    "مأمورية ثابتة", "نبطشية", "AltStore",
                    "LiveContainer", "واتوسي"]


def build_hotwords(vocab, corrections, cap_terms=40, cap_chars=300):
    """Personal dictionary for faster-whisper `hotwords`.

    Research (2026): initial_prompt only reaches the FIRST 30 s window
    when condition_on_previous_text=False, while hotwords are injected
    into EVERY window — that is why names deep in a long dictation
    kept coming out wrong. Keep the list short: hotwords+prompt share
    a ~223-token decoder budget and an over-long list can silently
    return zero segments, so cap terms and characters hard."""
    terms, seen = [], set()
    pool = list(BUILTIN_HOTWORDS) + list(vocab or []) + \
        [v for v in (corrections or {}).values() if v]
    for term in pool:
        term = str(term).strip()
        if not term or term.lower() in seen:
            continue
        if len(terms) >= cap_terms:
            break
        if len(" ".join(terms + [term])) > cap_chars:
            continue
        seen.add(term.lower())
        terms.append(term)
    return " ".join(terms) or None


def split_audio_chunks(audio, sample_rate=16000, max_seconds=25):
    """Split long audio into <=max_seconds chunks, cutting at the
    quietest 0.3 s window in the last 40% before each boundary so words
    are not sliced. Short audio returns [audio] unchanged."""
    audio = np.asarray(audio, dtype=np.float32).flatten()
    max_len = int(max_seconds * sample_rate)
    if len(audio) <= max_len:
        return [audio]
    chunks, start = [], 0
    while len(audio) - start > max_len:
        lo = start + int(max_len * 0.6)
        hi = start + max_len
        win = max(1, int(0.3 * sample_rate))
        seg = np.abs(audio[lo:hi])
        # energy of each 0.3 s window via cumulative sum
        csum = np.concatenate(([0.0], np.cumsum(seg, dtype=np.float64)))
        energy = csum[win:] - csum[:-win]
        cut = lo + int(np.argmin(energy)) + win // 2
        chunks.append(audio[start:cut])
        start = cut
    chunks.append(audio[start:])
    return [c for c in chunks if len(c) > sample_rate // 4]


# Simple app: record -> stop -> transcribe once -> insert. No streaming.
# ---------------------------------------------------------------------------
class SimpleDictation:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.state = "idle"
        self.lock = threading.Lock()
        self.frames = []
        self.stream = None
        self.typer = Typer()
        self.history = []
        self.mode = "dictation"      # or "edit" (selected-text command)
        self.selected_text = ""
        self.live_typed = ""         # text already typed live this session
        self._live_stop = threading.Event()
        self._live_thread = None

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
            print("faster-whisper is not installed. Run: py -m pip install -r requirements.txt")
            return False
        name = self.settings.get("model", EGYPTIAN_MODEL)
        device = str(self.settings.get("device", "auto")).lower()
        if device == "auto":
            device = "cuda" if self._cuda_available() else "cpu"
        compute = str(self.settings.get("compute_type", "auto")).lower()
        if compute == "auto":
            compute = "int8_float16" if device == "cuda" else "int8"
        for m_name, m_dev, m_comp in [(name, device, compute)] + [f for f in FALLBACKS if f[0] != name]:
            try:
                print("Loading speech model '{}' on {} ({}) ...".format(m_name, m_dev, m_comp), flush=True)
                print("(First run only: downloads ~1.6 GB from Hugging Face. After that: offline.)", flush=True)
                self.model = WhisperModel(m_name, device=m_dev, compute_type=m_comp,
                                          num_workers=2 if m_dev == "cuda" else 1)
                log("Model ready ({} on {})".format(m_name, m_dev))
                try:  # warm-up: first real dictation skips CUDA kernel init
                    list(self.model.transcribe(
                        np.zeros(SAMPLE_RATE // 2, dtype=np.float32),
                        language="ar", beam_size=1, without_timestamps=True)[0])
                    log("model warm-up done")
                except Exception:
                    pass
                return True
            except Exception as exc:
                print("Could not load '{}' on {}: {}".format(m_name, m_dev, exc), flush=True)
        print("No model could be loaded.")
        return False

    def _cb(self, indata, frames, time_info, status):
        self.frames.append(indata.copy())

    def _prompt(self):
        # Style sentence only. The word list moved to hotwords (every
        # window, not just the first) and a long prompt+hotwords can
        # blow the shared 223-token budget and drop whole segments.
        prompt = (self.settings.get("initial_prompt") or "").strip()
        first = prompt.split(".")[0].strip()
        return (first + ".") if first else None

    def _hotwords(self):
        return build_hotwords(load_vocab(), load_corrections())

    def _decode_params(self, beam=None):
        """سرعة/دقة: accuracy = beam 5 + temperature fallback + context;
        speed = beam from settings (2). Live typing passes beam=1."""
        if beam is not None:
            return {"beam_size": int(beam), "temperature": 0,
                    "condition_on_previous_text": False,
                    "repetition_penalty": 1.1, "no_repeat_ngram_size": 4,
                    "vad_parameters": {"threshold": 0.35,
                                       "min_silence_duration_ms": 500,
                                       "speech_pad_ms": 400}}
        if str(self.settings.get("accuracy_mode", "accuracy")).lower() == "speed":
            return {"beam_size": int(self.settings.get("beam_size", 2)),
                    "temperature": 0, "condition_on_previous_text": False,
                    "repetition_penalty": 1.1, "no_repeat_ngram_size": 4,
                    "vad_parameters": {"threshold": 0.35,
                                       "min_silence_duration_ms": 500,
                                       "speech_pad_ms": 400}}
        # v5.6: temperature ladder (6 retries) + conditioning on previous
        # text made LONG dictation slow and dropped/repeated parts.
        return {"beam_size": 5, "best_of": 5,
                "temperature": [0.0, 0.2],
                "condition_on_previous_text": False,
                "repetition_penalty": 1.1, "no_repeat_ngram_size": 4,
                # gentler VAD: do not clip a quiet first word
                "vad_parameters": {"threshold": 0.35,
                                   "min_silence_duration_ms": 500,
                                   "speech_pad_ms": 400}}

    def _transcribe_one(self, audio, beam=None, prompt=None):
        language = self.settings.get("language", "ar")
        if isinstance(language, str) and language.lower() == "auto":
            language = None
        segments, _ = self.model.transcribe(
            audio, language=language,
            vad_filter=True, without_timestamps=True,
            initial_prompt=prompt if prompt is not None else self._prompt(),
            hotwords=self._hotwords(),
            no_speech_threshold=0.6, **self._decode_params(beam))
        return "".join(s.text for s in segments).strip()

    def _transcribe_audio(self, audio, beam=None):
        """Long dictation: split into <=25 s chunks at the quietest point
        near each boundary and decode each once. Whisper's window is 30 s;
        one giant pass over minutes of speech drops parts and is slow.
        Chunking = completeness + no re-decode (Wispr-style segmentation,
        done locally after stop instead of streaming to cloud)."""
        audio = preprocess_audio(audio, SAMPLE_RATE)
        chunks = split_audio_chunks(audio, SAMPLE_RATE)
        if len(chunks) == 1:
            return self._transcribe_chunk_rescue(chunks[0], beam, 0, 1)
        log("long dictation: {:.0f}s -> {} chunks".format(
            len(audio) / SAMPLE_RATE, len(chunks)))
        # Decode chunks in parallel (CTranslate2 num_workers=2 on CUDA,
        # weights shared in VRAM): long dictation wall time roughly
        # halves vs one-by-one. No tail-context dependency between
        # chunks — hotwords carry the personal dictionary into every
        # chunk instead. Order is preserved by index.
        from concurrent.futures import ThreadPoolExecutor
        t_all = time.time()
        def work(i_chunk):
            i, chunk = i_chunk
            t0 = time.time()
            # v5.7.1 rescue: one failed chunk must not lose the whole
            # dictation — retry it once, keep every chunk that worked.
            text = self._transcribe_chunk_rescue(chunk, beam, i, len(chunks))
            log("chunk {}/{} {:.0f}s -> {} chars in {:.1f}s".format(
                i + 1, len(chunks), len(chunk) / SAMPLE_RATE,
                len(text), time.time() - t0))
            return i, text
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = dict(pool.map(work, enumerate(chunks)))
        failed = [i + 1 for i in sorted(results) if not results[i]]
        if failed:
            log("WARNING chunks {} empty/failed; typing the rest".format(failed))
            try:
                print("WARNING chunk {} missing; typed the rest".format(failed),
                      flush=True)
            except Exception:
                pass
        log("long dictation done: {} chunks in {:.1f}s".format(
            len(chunks), time.time() - t_all))
        return " ".join(results[i] for i in sorted(results)
                        if results[i]).strip()

    def _transcribe_chunk_rescue(self, chunk, beam, i, total):
        """Transcribe one chunk; on error or suspicious empty result
        retry once. Returns '' only if both attempts fail/empty."""
        for attempt in (1, 2):
            try:
                text = self._transcribe_one(chunk, beam)
            except Exception as e:
                log("chunk {}/{} attempt {} FAILED: {!r}".format(
                    i + 1, total, attempt, e))
                continue
            if text:
                return text
            # empty from a long chunk is suspicious (silence is short);
            # retry once, then accept empty
            if attempt == 1 and len(chunk) > 3 * SAMPLE_RATE:
                log("chunk {}/{} empty, retrying once".format(i + 1, total))
                continue
            return ""
        return ""

    def _maybe_clean(self, text):
        if self.settings.get("cleanup_fillers", True):
            text = clean_fillers(text)
        return apply_corrections(text, load_corrections())

    # -- live typing (opt-in, append-only since v5.4.1) -------------------------------
    def _live_loop(self):
        """Append-only live typing, gentle on the GPU.

        Bola's trial of the old version: it typed, deleted, rewrote and
        spun the laptop fan. Causes: re-transcribing the whole growing
        recording every 1.4 s (quadratic GPU load) and diffing visible
        text. Now: 3 s chunks, beam=1, adaptive backoff if a partial is
        slow, partials stop on long recordings, and visible text is
        NEVER deleted or rewritten while speaking — we only append
        stable words that extend exactly what is already on screen.
        If a partial disagrees with what was typed, we simply wait;
        the final pass on stop appends the rest (or, only then,
        corrects the tail once).
        """
        interval = 3.0
        last_len = 0
        while not self._live_stop.wait(interval):
            try:
                if self.state != "recording" or not self.frames:
                    continue
                audio = np.concatenate(list(self.frames), axis=0).flatten().astype(np.float32)
                # need >=2 s of NEW speech since last partial, cap length
                if len(audio) - last_len < 2 * SAMPLE_RATE:
                    continue
                if len(audio) > 60 * SAMPLE_RATE:
                    continue  # long dictation: final pass only, no fan
                last_len = len(audio)
                t0 = time.time()
                raw = self._maybe_clean(self._transcribe_audio(audio, beam=1))
                took = time.time() - t0
                if took > 2.0:
                    interval = min(interval * 1.5, 8.0)  # GPU busy: back off
                    log("live partial slow ({:.1f}s), interval -> {:.1f}s".format(took, interval))
                words = raw.split()
                if len(words) <= 4:
                    continue
                stable_words = words[:-4]  # hold last 4 until they settle
                typed_words = self.live_typed.split()
                # append-only: stable must extend exactly what is shown
                if stable_words[:len(typed_words)] != typed_words:
                    continue
                new_words = stable_words[len(typed_words):]
                if not new_words:
                    continue
                chunk = " " + " ".join(new_words)
                wait_modifiers_released(timeout=0.5)
                self.typer.type_text(chunk)
                self.live_typed += chunk
            except Exception as exc:
                log("live typing hiccup (continuing): {}".format(exc))

    def _reconcile_typed(self, desired):
        """FINAL pass only: make the target show `desired`."""
        cur = self.live_typed
        if desired == cur:
            return
        i = 0
        while i < min(len(cur), len(desired)) and cur[i] == desired[i]:
            i += 1
        if len(cur) > i:
            self.typer.backspace(len(cur) - i)
        if len(desired) > i:
            wait_modifiers_released(timeout=0.5)
            self.typer.type_text(desired[i:])
        self.live_typed = desired

    # -- selected-text editing via local Ollama/Qwen -----------------------
    def edit_toggle(self):
        with self.lock:
            state = self.state
        if state == "recording" and self.mode == "edit":
            self.toggle()  # stop -> _finish handles edit mode
            return
        if state != "idle":
            return
        # Capture selection BEFORE recording: focus target, Ctrl+C, read.
        self.typer.capture_target()
        self.typer.ensure_target_foreground()
        wait_modifiers_released()
        old_clip = None
        try:
            old_clip = pyperclip.paste() if pyperclip else None
        except Exception:
            pass
        self.typer.send_ctrl_key(0x43)  # Ctrl+C
        time.sleep(0.25)
        selected = ""
        try:
            selected = (pyperclip.paste() if pyperclip else "") or ""
        except Exception:
            pass
        if not selected.strip() or selected == old_clip:
            beep(self.settings, "error")
            log("edit: no text selected")
            if UI is not None:
                UI.set_status("حدد نص الأول وبعدين دوس Ctrl+Alt+E وقول الأمر")
                UI.show_main()
            return
        self.selected_text = selected
        self.mode = "edit"
        log("edit: captured {} chars, listening for command".format(len(selected)))
        self.toggle()

    def _ollama_transform(self, command, text):
        """Returns transformed text, or None with a clear Arabic reason."""
        import urllib.request
        base = str(self.settings.get("ollama_url", "http://localhost:11434")).rstrip("/")
        try:
            with urllib.request.urlopen(base + "/api/tags", timeout=3) as r:
                tags = json.loads(r.read().decode("utf-8"))
        except Exception:
            return None, ("تحرير النص محتاج Ollama شغال على اللاب (مجاني ومحلي). "
                          "نزّله من ollama.com وبعدين شغّل: ollama pull qwen2.5:7b "
                          "وسيبه شغال، وجرّب تاني.")
        models = [m.get("name", "") for m in tags.get("models", [])]
        model = str(self.settings.get("ollama_model") or "")
        if not model:
            model = next((m for m in models if "qwen" in m.lower()),
                         models[0] if models else "")
        if not model:
            return None, ("Ollama شغال بس مفيش موديل. شغّل: ollama pull qwen2.5:7b "
                          "وبعدين جرّب تاني.")
        cmd = command.strip()
        if any(k in cmd for k in ("ترجم", "translate")):
            task = "ترجم النص التالي للإنجليزية" if "انجليزي" in cmd or "إنجليزي" in cmd \
                else "ترجم النص التالي للعربية"
        elif any(k in cmd for k in ("لخص", "اختصر", "ملخص")):
            task = "لخّص النص التالي باختصار مع الحفاظ على المعنى"
        elif any(k in cmd for k in ("صحح", "تصحيح", "املاء", "إملاء")):
            task = "صحّح الأخطاء الإملائية والنحوية في النص التالي من غير ما تغيّر المعنى أو اللهجة"
        elif any(k in cmd for k in ("رسمي", "مهذب")):
            task = "أعد صياغة النص التالي بصيغة رسمية مهذبة"
        else:
            task = "نفّذ الأمر التالي على النص: " + cmd
        prompt = (task + ". رد بالنص الناتج بس، من غير أي شرح أو مقدمة.\n\nالنص:\n" + text)
        body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(base + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                out = json.loads(r.read().decode("utf-8")).get("response", "").strip()
        except Exception as exc:
            return None, "Ollama ما ردش ({}) — اتأكد إنه شغال وجرّب تاني.".format(exc)
        return (out or None), ("" if out else "الموديل رجّع نص فاضي، جرّب تاني.")


    # -- AI assistant by voice (Ctrl+Alt+A) + optional LLM cleanup -------
    def _ollama_model_or_problem(self):
        """(base, model, problem) — shared Ollama discovery."""
        import urllib.request
        base = str(self.settings.get("ollama_url", "http://localhost:11434")).rstrip("/")
        try:
            with urllib.request.urlopen(base + "/api/tags", timeout=3) as r:
                tags = json.loads(r.read().decode("utf-8"))
        except Exception:
            return base, "", ("المساعد محتاج Ollama شغال على اللاب (مجاني ومحلي، من غير نت). "
                              "نزّله من ollama.com وبعدين شغّل: ollama pull qwen2.5:7b "
                              "وسيبه شغال، وجرّب تاني.")
        models = [m.get("name", "") for m in tags.get("models", [])]
        model = str(self.settings.get("ollama_model") or "")
        if not model:
            model = next((m for m in models if "qwen" in m.lower()),
                         models[0] if models else "")
        if not model:
            return base, "", "Ollama شغال بس مفيش موديل. شغّل: ollama pull qwen2.5:7b وبعدين جرّب تاني."
        return base, model, ""

    def _ollama_generate(self, prompt, timeout=180):
        import urllib.request
        base, model, problem = self._ollama_model_or_problem()
        if problem:
            return None, problem
        body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(base + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read().decode("utf-8")).get("response", "").strip()
        except Exception as exc:
            return None, "Ollama ما ردش ({}) — اتأكد إنه شغال وجرّب تاني.".format(exc)
        return (out or None), ("" if out else "الموديل رجّع نص فاضي، جرّب تاني.")

    def assistant_toggle(self):
        with self.lock:
            state = self.state
        if state == "recording" and self.mode == "assistant":
            self.toggle()
            return
        if state != "idle":
            return
        self.mode = "assistant"
        log("assistant: listening for question")
        if UI is not None:
            UI.set_status("🤖 اسأل سؤالك وبعدين دوس Ctrl+Alt+A تاني")
        self.toggle()

    def _speak(self, text):
        """Optional TTS via Windows SAPI (no extra deps)."""
        try:
            import subprocess
            safe = text.replace("'", " ")[:600]
            ps = ("Add-Type -AssemblyName System.Speech; "
                  "$v=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  "$v.Speak('{}')").format(safe)
            subprocess.Popen(["powershell", "-NoProfile", "-Command", ps],
                             creationflags=0x08000000)
        except Exception as exc:
            log("tts failed: {}".format(exc))

    def _llm_cleanup(self, text):
        """Optional Qwen punctuation/cleanup pass (Handy/OpenWhispr style).
        Conservative prompt, short timeout, any failure returns raw text —
        dictation must never break or hang because of cleanup."""
        if not self.settings.get("llm_cleanup") or len(text) < 15:
            return text
        prompt = ("صحّح علامات الترقيم والإملاء في النص المصري التالي وحافظ على "
                  "الكلمات والمعنى واللهجة زي ما هي بالظبط، من غير ما تضيف أو "
                  "تحذف معلومة. رد بالنص بس.\n\nالنص:\n" + text)
        out, problem = self._ollama_generate(prompt, timeout=25)
        if out and 0.5 * len(text) <= len(out) <= 1.6 * len(text) + 20:
            log("llm cleanup applied")
            return out
        log("llm cleanup skipped: {}".format(problem or "length guard"))
        return text

    # -- audio file transcription ------------------------------------------
    def transcribe_file(self, path):
        def work():
            try:
                if UI is not None:
                    UI.set_status("بيفرّغ الملف الصوتي…")
                if not self.load_model():
                    raise RuntimeError("model not loaded")
                language = self.settings.get("language", "ar")
                if isinstance(language, str) and language.lower() == "auto":
                    language = None
                segments, _ = self.model.transcribe(
                    str(path), language=language,
                    vad_filter=True, initial_prompt=self._prompt(),
                    **self._decode_params())
                parts = [self._maybe_clean(s.text.strip()) for s in segments]
                text = "\n".join(p for p in parts if p).strip()
                if not text:
                    raise RuntimeError("nothing recognized in file")
                out_path = Path(path).with_suffix(".txt")
                try:
                    out_path.write_text(text, encoding="utf-8")
                except Exception:
                    out_path = APP_DIR / (Path(path).stem + ".txt")
                    out_path.write_text(text, encoding="utf-8")
                if pyperclip is not None:
                    try: pyperclip.copy(text)
                    except Exception: pass
                log_history(text[:500])
                log("file transcribed -> {}".format(out_path))
                beep(self.settings, "done")
                if UI is not None:
                    UI.set_status("خلص التفريغ ✅ النص في {} واتنسخ في الحافظة".format(out_path.name))
                    UI.refresh_soon(); UI.show_main()
            except Exception as exc:
                log("file transcription failed: {}".format(exc))
                beep(self.settings, "error")
                if UI is not None:
                    UI.set_status("تفريغ الملف ما نفعش: {}".format(exc))
                    UI.show_main()
        threading.Thread(target=work, daemon=True).start()

    def toggle(self):
        with self.lock:
            if self.state == "idle":
                self.state = "recording"; starting = True
            elif self.state == "recording":
                self.state = "transcribing"; starting = False
            else:
                return
        if starting:
            self.typer.capture_target()
            beep(self.settings, "start")
            if not self.load_model():
                with self.lock: self.state = "idle"
                return
            wait_modifiers_released()
            self.frames = []
            try:
                self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                                             dtype="float32", callback=self._cb)
                self.stream.start()
            except Exception as exc:
                print("Could not start recording: {}".format(exc), flush=True)
                beep(self.settings, "error")
                with self.lock: self.state = "idle"
                return
            self.live_typed = ""
            if self.mode == "dictation" and self.settings.get("live_typing"):
                self._live_stop.clear()
                self._live_thread = threading.Thread(target=self._live_loop, daemon=True)
                self._live_thread.start()
                print("● recording (live typing ON)…", flush=True)
            else:
                print("● recording… speak, then press Ctrl+Alt+D again", flush=True)
        else:
            beep(self.settings, "stop")
            audio = None
            if self.stream is not None:
                try:
                    self.stream.stop(); self.stream.close()
                except Exception:
                    pass
                self.stream = None
            if self.frames:
                audio = np.concatenate(list(self.frames), axis=0).flatten().astype(np.float32)
            self.frames = []
            self._live_stop.set()
            if self._live_thread is not None:
                self._live_thread.join(timeout=20)
                self._live_thread = None
            threading.Thread(target=self._finish, args=(audio,), daemon=True).start()

    def _finish(self, audio):
        try:
            if audio is None or len(audio) < SAMPLE_RATE // 4:
                print("Nothing recorded — too short.", flush=True)
                return
            print("… transcribing …", flush=True)
            raw = self._transcribe_audio(audio)
            if not raw:
                print("Nothing was recognized. Try again, closer to the mic.", flush=True)
                if self.live_typed:
                    self._reconcile_typed("")
                return
            if self.mode == "assistant":
                question = self._maybe_clean(raw)
                print("assistant question: {}".format(question), flush=True)
                if UI is not None:
                    UI.set_status("🤖 بيفكر…")
                prompt = ("انت مساعد ذكي بيرد بالعربي المصري البسيط. جاوب على السؤال "
                          "التالي إجابة واضحة ومختصرة على قد السؤال، من غير مقدمات "
                          "طويلة.\n\nالسؤال: " + question)
                answer, problem = self._ollama_generate(prompt)
                if answer is None:
                    print(problem, flush=True)
                    beep(self.settings, "error")
                    if UI is not None:
                        UI.set_status(problem); UI.show_main()
                    return
                wait_modifiers_released()
                self.typer.ensure_target_foreground()
                time.sleep(0.15)
                if pyperclip is not None:
                    pyperclip.copy(answer); time.sleep(0.08)
                    self.typer.send_ctrl_key(0x56)  # Ctrl+V at cursor
                else:
                    self.typer.type_text(answer)
                log_history("🤖 " + answer[:500])
                print("✓ assistant: {}".format(answer[:80]), flush=True)
                if UI is not None:
                    UI.set_status("🤖 " + answer[:120]); UI.refresh_soon()
                if self.settings.get("assistant_tts"):
                    self._speak(answer)
                beep(self.settings, "done")
                return
            if self.mode == "edit":
                command = self._maybe_clean(raw)
                print("edit command: {}".format(command), flush=True)
                result, problem = self._ollama_transform(command, self.selected_text)
                if result is None:
                    print(problem, flush=True)
                    beep(self.settings, "error")
                    if UI is not None:
                        UI.set_status(problem)
                        UI.show_main()
                    return
                wait_modifiers_released()
                self.typer.ensure_target_foreground()
                time.sleep(0.15)
                # Selection should still be highlighted; typing/pasting
                # replaces it. Paste is safest for long text.
                if pyperclip is not None:
                    pyperclip.copy(result)
                    time.sleep(0.08)
                    self.typer.send_ctrl_key(0x56)  # Ctrl+V
                else:
                    self.typer.type_text(result)
                log_history(result[:500])
                print("✓ edited: {}".format(result[:80]), flush=True)
                beep(self.settings, "done")
                return
            raw = self._llm_cleanup(self._maybe_clean(raw))
            snippets = load_snippets()
            if raw.strip() in snippets:
                raw = snippets[raw.strip()]
            if self.settings.get("voice_commands", True):
                ops = parse_commands(raw)
            else:
                ops = [("text", raw)]
            rendered, self.history = render_ops(ops, list(self.history))
            backspaces = len(rendered) - len(rendered.lstrip("\x08"))
            body = rendered[backspaces:]
            body = post_process(body, self.settings.get("auto_punctuation", True)) if body.strip() else body
            wait_modifiers_released()
            if self.live_typed:
                # Live mode: correct whatever is already on screen.
                desired = (" " + body) if body and body[0] not in ".،؟!ء\n" else body
                if backspaces:
                    desired = self.live_typed[:max(0, len(self.live_typed) - backspaces)] + desired
                self._reconcile_typed(desired)
                self.live_typed = ""
            else:
                if backspaces:
                    self.typer.backspace(backspaces)
                if body:
                    text = body if body[0] in ".،؟!ء\n" else " " + body
                    self.typer.type_text(text)
            if body:
                self.history.append(body)
                log_history(body)
            print("✓ done: {}".format(body or "(command executed)"), flush=True)
            beep(self.settings, "done")
        except Exception as exc:
            print("Something went wrong: {}".format(exc), flush=True)
            beep(self.settings, "error")
        finally:
            self.mode = "dictation"
            self.selected_text = ""
            with self.lock:
                self.state = "idle"
            print("Ready. Waiting for Ctrl+Alt+D…", flush=True)



# ---------------------------------------------------------------------------
# Autostart (HKCU Run) + system tray (hide like IDM: no taskbar, no Alt-Tab)
# ---------------------------------------------------------------------------
def set_autostart(enabled):
    if sys.platform != "win32":
        return False
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                             r"Software\Microsoft\Windows\CurrentVersion\Run",
                             0, winreg.KEY_SET_VALUE)
        if enabled:
            target = sys.executable if getattr(sys, "frozen", False) else \
                '"{}" "{}"'.format(sys.executable, Path(__file__).resolve())
            winreg.SetValueEx(key, "BolaBoard", 0, winreg.REG_SZ, '"{}"'.format(target) if getattr(sys, "frozen", False) else target)
        else:
            try: winreg.DeleteValue(key, "BolaBoard")
            except FileNotFoundError: pass
        winreg.CloseKey(key)
        return True
    except Exception as exc:
        log("autostart failed: {}".format(exc)); return False


def icon_path():
    for cand in (APP_DIR / "icon.png",
                 Path(getattr(sys, "_MEIPASS", "")) / "icon.png"):
        if cand.exists():
            return cand
    return None


TRAY = None
def start_tray(ui):
    """Tray icon; window withdrawn = absent from taskbar and Alt-Tab."""
    global TRAY
    try:
        import pystray
        from PIL import Image
        ip = icon_path()
        img = Image.open(ip) if ip else Image.new("RGB", (64, 64), (30, 100, 200))
        menu = pystray.Menu(
            pystray.MenuItem("فتح BolaBoard", lambda: ui.show_main(), default=True),
            pystray.MenuItem("الحافظة والتاريخ", lambda: ui.show()),
            pystray.MenuItem("خروج", lambda: ui.quit_app()))
        TRAY = pystray.Icon("BolaBoard", img, "BolaBoard — Ctrl+Alt+D للإملاء", menu)
        threading.Thread(target=TRAY.run, daemon=True).start()
        log("tray icon started")
        return True
    except Exception as exc:
        log("tray unavailable: {}".format(exc)); return False


def ensure_desktop_shortcut():
    """First run: create Desktop shortcut automatically (Windows only)."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return
    try:
        desktop = Path(os.environ.get("USERPROFILE", "")) / "Desktop"
        if (desktop / "BolaBoard.lnk").exists():
            return
        import subprocess
        ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut("
              "[Environment]::GetFolderPath('Desktop')+'\\BolaBoard.lnk');"
              "$s.TargetPath='{}';$s.WorkingDirectory='{}';$s.Save()").format(
                  sys.executable, str(APP_DIR))
        subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       creationflags=0x08000000, timeout=20)
        log("desktop shortcut created")
    except Exception as exc:
        log("shortcut failed: {}".format(exc))


# ---------------------------------------------------------------------------
# Clipboard / history page (Ctrl+Alt+V). This is where the clipboard lives:
# 📌 pinned (saved in pinned.json), 📋 copied texts, 🎤 past dictations.
# Click an item to insert it into the app you were in; double-click pins.
# ---------------------------------------------------------------------------
UI = None

class ClipboardPage:
    def __init__(self, app, settings):
        import tkinter as tk
        self.tk = tk
        self.app = app
        self.settings = settings
        self.pinned = load_pinned()
        self.root = tk.Tk()
        self.root.title("BolaBoard — الإملاء المصري")
        self.root.geometry("520x640")
        try:
            ip = icon_path()
            if ip:
                self._icon_img = tk.PhotoImage(file=str(ip))
                self.root.iconphoto(True, self._icon_img)
        except Exception:
            pass
        self.status = tk.Label(self.root, text="بيحمّل الموديل…", font=("Segoe UI", 13, "bold"))
        self.status.pack(pady=8)
        tk.Label(self.root, text="الموديل: مصري (Whisper large-v3) على كارت الشاشة",
                 font=("Segoe UI", 10)).pack()
        opts = tk.Frame(self.root); opts.pack(pady=4)
        self.var_beep = tk.BooleanVar(value=bool(settings.get("beep", True)))
        self.var_auto = tk.BooleanVar(value=bool(settings.get("autostart", False)))
        tk.Checkbutton(opts, text="صوت البداية والنهاية", variable=self.var_beep,
                       command=self._save_opts).pack(side="left", padx=4)
        tk.Checkbutton(opts, text="يشتغل مع الويندوز", variable=self.var_auto,
                       command=self._save_opts).pack(side="left", padx=4)
        opts2 = tk.Frame(self.root); opts2.pack(pady=2)
        self.var_clean = tk.BooleanVar(value=bool(settings.get("cleanup_fillers", True)))
        tk.Checkbutton(opts2, text="شيل التردد والتكرار (أأأ…)", variable=self.var_clean,
                       command=self._save_opts).pack(side="left", padx=4)
        opts3 = tk.Frame(self.root); opts3.pack(pady=2)
        tk.Label(opts3, text="وضع الإملاء:", font=("Segoe UI", 10)).pack(side="left", padx=4)
        self.var_mode = tk.StringVar(
            value="speed" if str(settings.get("accuracy_mode", "accuracy")).lower() == "speed" else "accuracy")
        tk.Radiobutton(opts3, text="دقة أعلى 🎯", variable=self.var_mode,
                       value="accuracy", command=self._save_opts).pack(side="left", padx=4)
        tk.Radiobutton(opts3, text="سرعة ⚡", variable=self.var_mode,
                       value="speed", command=self._save_opts).pack(side="left", padx=4)
        tk.Button(opts3, text="تصحيحاتي ✏️", font=("Segoe UI", 10),
                  command=self._open_corrections).pack(side="left", padx=8)
        tk.Label(self.root, text="قفل النافذة أو تصغيرها بيخفيها جنب الساعة (مش في شريط المهام ولا Alt+Tab)، والبرنامج شغال",
                 font=("Segoe UI", 9)).pack()
        tk.Label(self.root, text="Ctrl+Alt+D للإملاء  •  Ctrl+Alt+V للحافظة\nدوس على أي حاجة عشان تدخلها في البرنامج اللي كنت فيه، ودوس مرتين للتثبيت 📌",
                 font=("Segoe UI", 10), justify="center").pack(pady=2)
        frame = tk.Frame(self.root); frame.pack(fill="both", expand=True, padx=10, pady=8)
        self.listbox = tk.Listbox(frame, font=("Segoe UI", 11), activestyle="dotbox")
        scroll = tk.Scrollbar(frame, orient="vertical", command=self.listbox.yview)
        self.listbox.config(yscrollcommand=scroll.set)
        self.listbox.pack(side="left", fill="both", expand=True); scroll.pack(side="right", fill="y")
        self.listbox.bind("<Double-Button-1>", self._toggle_pin)
        btns = tk.Frame(self.root); btns.pack(pady=8)
        tk.Button(btns, text="إدخال المحدد", font=("Segoe UI", 11), command=self._insert).pack(side="left", padx=4)
        tk.Button(btns, text="تثبيت / إلغاء تثبيت 📌", font=("Segoe UI", 11), command=self._toggle_pin).pack(side="left", padx=4)
        tk.Button(btns, text="نسخ", font=("Segoe UI", 11), command=self._copy).pack(side="left", padx=4)
        tk.Button(btns, text="تفريغ ملف صوتي 🎧", font=("Segoe UI", 11), command=self._pick_file).pack(side="left", padx=4)
        self.items = []
        self.root.protocol("WM_DELETE_WINDOW", self.hide)
        self.root.bind("<Unmap>", self._on_unmap)
        self.refresh()

    def set_status(self, text):
        try: self.root.after(0, lambda: self.status.config(text=text))
        except Exception: pass

    def refresh_soon(self):
        try: self.root.after(0, self.refresh)
        except Exception: pass

    def refresh(self):
        self.items = ([("📌 " + t, t) for t in self.pinned] +
                      [("📋 " + e["text"].replace("\n", " ")[:90], e["text"]) for e in CLIP_ENTRIES] +
                      [("🎤 " + e["text"].replace("\n", " ")[:90], e["text"]) for e in HISTORY_ENTRIES])
        self.listbox.delete(0, "end")
        for label, _ in self.items:
            self.listbox.insert("end", label)
        if not self.items:
            self.listbox.insert("end", "لسه فاضي — انسخ أي نص أو املّي بـ Ctrl+Alt+D وهيظهر هنا")

    def _selected(self):
        sel = self.listbox.curselection()
        if sel and sel[0] < len(self.items):
            return self.items[sel[0]][1]
        return None

    def _insert(self):
        text = self._selected()
        if not text:
            return
        self.hide()
        def go():
            time.sleep(0.25)
            wait_modifiers_released()
            self.app.typer.type_text(text)
        threading.Thread(target=go, daemon=True).start()

    def _open_corrections(self):
        """تصحيحاتي: wrong-as-heard -> right. Saved in corrections.json,
        applied to every dictation and fed into recognition."""
        tk = self.tk
        win = tk.Toplevel(self.root)
        win.title("BolaBoard — تصحيحاتي")
        win.geometry("460x420")
        tk.Label(win, text="لو البرنامج سمع كلمة غلط، اكتبها زي ما سمعها واكتب الصح، وهيتصلح لوحده كل مرة بعد كده",
                 font=("Segoe UI", 10), justify="center").pack(pady=8)
        lb = tk.Listbox(win, font=("Segoe UI", 11))
        lb.pack(fill="both", expand=True, padx=10)
        corrections = load_corrections()
        def redraw():
            lb.delete(0, "end")
            for wrong in sorted(corrections):
                lb.insert("end", "{}  ←  {}".format(corrections[wrong], wrong))
        redraw()
        row = tk.Frame(win); row.pack(pady=6)
        tk.Label(row, text="سمعها:").pack(side="left")
        e_wrong = tk.Entry(row, width=16, font=("Segoe UI", 11)); e_wrong.pack(side="left", padx=4)
        tk.Label(row, text="الصح:").pack(side="left")
        e_right = tk.Entry(row, width=16, font=("Segoe UI", 11)); e_right.pack(side="left", padx=4)
        def add():
            wrong, right = e_wrong.get().strip(), e_right.get().strip()
            if wrong and right:
                corrections[wrong] = right
                save_corrections(corrections); redraw()
                e_wrong.delete(0, "end"); e_right.delete(0, "end")
                log("correction added: {} -> {}".format(wrong, right))
        def delete():
            sel = lb.curselection()
            if sel:
                wrong = sorted(corrections)[sel[0]]
                del corrections[wrong]
                save_corrections(corrections); redraw()
        btns = tk.Frame(win); btns.pack(pady=6)
        tk.Button(btns, text="إضافة", font=("Segoe UI", 11), command=add).pack(side="left", padx=4)
        tk.Button(btns, text="مسح المحدد", font=("Segoe UI", 11), command=delete).pack(side="left", padx=4)
        tk.Button(btns, text="قفل", font=("Segoe UI", 11), command=win.destroy).pack(side="left", padx=4)

    def _pick_file(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="اختار ملف صوتي للتفريغ",
            filetypes=[("ملفات صوتية", "*.mp3 *.wav *.m4a *.ogg *.opus *.flac *.aac *.wma *.mp4"),
                       ("كل الملفات", "*.*")])
        if path:
            self.app.transcribe_file(path)

    def _copy(self):
        text = self._selected()
        if text and pyperclip is not None:
            try: pyperclip.copy(text)
            except Exception: pass

    def _toggle_pin(self, event=None):
        text = self._selected()
        if not text:
            return
        if text in self.pinned:
            self.pinned.remove(text)
        else:
            self.pinned.insert(0, text)
        save_pinned(self.pinned)
        self.refresh()

    def show(self):
        # Remember the app Bola was in BEFORE our page takes focus, so
        # inserting returns the text there.
        self.app.typer.capture_target()
        self.refresh()
        self.root.after(0, self._show_now)

    def _show_now(self):
        self.root.deiconify(); self.root.lift(); self.root.focus_force()

    def hide(self):
        self.root.withdraw()

    def _on_unmap(self, event=None):
        # Minimize -> hide to tray entirely (IDM behaviour).
        try:
            if self.root.state() == "iconic":
                self.root.withdraw()
        except Exception:
            pass

    def show_main(self):
        self.refresh()
        self.root.after(0, self._show_now)

    def quit_app(self):
        try:
            if TRAY is not None: TRAY.stop()
        except Exception:
            pass
        os._exit(0)

    def _save_opts(self):
        self.settings["beep"] = bool(self.var_beep.get())
        self.settings["autostart"] = bool(self.var_auto.get())
        self.settings["hold_to_talk"] = False
        self.settings["cleanup_fillers"] = bool(self.var_clean.get())
        self.settings["live_typing"] = False
        self.settings["accuracy_mode"] = self.var_mode.get()
        self.settings["llm_cleanup"] = False
        self.settings["assistant_tts"] = False
        self.settings["settings_version"] = 560
        save_settings(self.settings)
        set_autostart(self.settings["autostart"])
        log("options saved: beep={} autostart={} hold={} (hold applies next start)".format(
            self.settings["beep"], self.settings["autostart"], self.settings["hold_to_talk"]))

    def run(self):
        self.root.mainloop()


def start_hold_to_talk(app):
    """Hold Ctrl+Alt+D to record, release to insert (option, default off)."""
    pressed = set()
    def on_press(key):
        try:
            name = key.char.lower() if getattr(key, "char", None) else str(key)
        except Exception:
            name = str(key)
        pressed.add(name)
        if "d" in pressed and any("ctrl" in k for k in pressed) and \
           any("alt" in k for k in pressed) and app.state == "idle":
            threading.Thread(target=app.toggle, daemon=True).start()
    def on_release(key):
        try:
            name = key.char.lower() if getattr(key, "char", None) else str(key)
        except Exception:
            name = str(key)
        was = "d" in pressed
        pressed.discard(name)
        if was and name == "d" and app.state == "recording":
            threading.Thread(target=app.toggle, daemon=True).start()
    listener = pynput_keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    DIAG["hotkey_registered"] = "OK (hold-to-talk)"
    DIAG["hotkey_method"] = "pynput hold"
    log("hold-to-talk enabled")
    return listener


def main():
    global UI
    settings = load_settings()
    load_history_file()
    app = SimpleDictation(settings)
    hotkey_str = str(settings.get("hotkey", "ctrl+alt+d"))
    clip_hotkey = str(settings.get("clipboard_hotkey", "ctrl+alt+v"))
    smoke = "--smoke" in sys.argv
    log("BolaBoard v5.4.1 starting; hotkey={} clipboard={}".format(hotkey_str, clip_hotkey))
    if smoke:
        def _watchdog():
            time.sleep(25)
            log("SMOKE watchdog exit; hotkey_registered={}".format(DIAG["hotkey_registered"]))
            os._exit(0 if str(DIAG["hotkey_registered"]).startswith("OK") else 2)
        threading.Thread(target=_watchdog, daemon=True).start()
    if smoke:
        # CI smoke: no Tk window/tray (headless runner can hang there);
        # registering the real hotkeys is what we verify.
        UI = None
    else:
        try:
            UI = ClipboardPage(app, settings)
        except Exception as exc:
            log("clipboard page unavailable: {}".format(exc)); UI = None
    bindings = {}
    if settings.get("hold_to_talk"):
        start_hold_to_talk(app)  # press-and-hold instead of toggle
    else:
        bindings[hotkey_str] = app.toggle
    if UI is not None:
        bindings[clip_hotkey] = UI.show
    # v5.6: Qwen edit/assistant hotkeys unregistered (Bola: Qwen not
    # working well); code kept dormant for a possible later retry.
    log("bindings: {}".format(list(bindings)))
    if bindings:
        start_hotkeys(bindings)
    log("hotkeys started: {}".format(DIAG["hotkey_registered"]))
    if UI is not None:
        start_tray(UI)
        if settings.get("start_hidden", True) and not smoke:
            UI.hide()  # lives in tray; hotkey + tray click bring it back
    if not smoke:
        ensure_desktop_shortcut()
        threading.Thread(target=clipboard_watcher, daemon=True).start()
    def load():
        ok = True if os.environ.get("BOLABOARD_SMOKE_SKIP_MODEL") else app.load_model()
        if UI is not None:
            UI.set_status("جاهز ✅  دوس Ctrl+Alt+D واتكلم" if ok else "الموديل ما اتحملش — شوف bolaboard.log")
        if smoke:
            log("SMOKE: hotkey_registered={} method={} model_loaded={}".format(
                DIAG["hotkey_registered"], DIAG["hotkey_method"], ok))
            print("SMOKE_OK" if DIAG["hotkey_registered"].startswith("OK") else "SMOKE_FAIL", flush=True)
            os._exit(0 if DIAG["hotkey_registered"].startswith("OK") else 2)
    threading.Thread(target=load, daemon=True).start()
    if UI is not None:
        UI.run()
    else:
        try:
            while True: time.sleep(3600)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
