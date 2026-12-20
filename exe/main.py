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
    "autostart": False,
    "start_hidden": True,
    "clipboard_hotkey": "ctrl+alt+v",
    "cleanup_fillers": True,
    "settings_version": 550,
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
                # v5.5: sentence-lock dictation is THE behaviour (no
                # live-typing toggle); hold-to-talk and all Qwen/Ollama
                # options removed from UI at Bola's request. Strip the
                # old keys so nothing dormant can switch itself back on.
                for k in ("hold_to_talk", "live_typing", "edit_hotkey",
                          "assistant_hotkey", "assistant_tts",
                          "llm_cleanup", "ollama_url", "ollama_model"):
                    settings.pop(k, None)
                settings["settings_version"] = 550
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
# Simple app: record -> stop -> transcribe once -> insert. No streaming.
# ---------------------------------------------------------------------------

def find_sentence_cut(audio, sample_rate=SAMPLE_RATE, silence_s=0.7,
                      min_speech_s=0.6, max_chunk_s=20.0):
    """Return sample index where a completed sentence ends, or None.

    Bola's sentence-lock design: a sentence is finished when he pauses.
    We cut ONLY at that pause, transcribe just that chunk once, type it,
    and never touch it again. Detection is plain energy VAD on 30 ms
    frames with an adaptive threshold (quiet room / loud mic both work).
    A hard cap cuts very long unbroken speech at its quietest recent
    point so delay can never grow with recording length.
    """
    if audio is None or len(audio) < sample_rate // 2:
        return None
    frame = max(1, int(sample_rate * 0.03))
    n = len(audio) // frame
    if n < 10:
        return None
    frames = audio[:n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    peak = float(np.percentile(rms, 90)) if n else 0.0
    if peak < 0.004:
        return None  # nothing but silence so far
    threshold = max(0.006, 0.18 * peak)
    speech = rms > threshold
    if not speech.any():
        return None
    last_speech = int(np.max(np.nonzero(speech)[0]))
    speech_frames = int(speech[:last_speech + 1].sum())
    trailing_silence_s = (n - 1 - last_speech) * 0.03
    if speech_frames * 0.03 >= min_speech_s and trailing_silence_s >= silence_s:
        cut = min(len(audio), (last_speech + 1) * frame + int(sample_rate * 0.25))
        return cut
    if len(audio) >= max_chunk_s * sample_rate:
        # Unbroken speech too long: cut at quietest frame in last 5 s.
        lo = max(0, n - int(5 / 0.03))
        quiet = lo + int(np.argmin(rms[lo:n]))
        return max(frame, quiet * frame)
    return None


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
        self.mode = "dictation"
        self.selected_text = ""
        # sentence-lock session state
        self._pending = None         # un-transcribed audio (np array)
        self._frames_seen = 0
        self._locked_count = 0       # sentences typed+locked this session
        self._sentence_stop = threading.Event()
        self._sentence_thread = None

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
                self.model = WhisperModel(m_name, device=m_dev, compute_type=m_comp)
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
        prompt = self.settings.get("initial_prompt") or ""
        extra = list(load_vocab())
        # words Bola corrected before bias recognition toward the fix
        for right in load_corrections().values():
            if right and right not in extra:
                extra.append(right)
        if extra:
            prompt = (prompt + " كلمات مهمة: " + "، ".join(extra[:60])).strip()
        return prompt or None

    def _decode_params(self, beam=None):
        """سرعة/دقة: accuracy = beam 5 + temperature fallback + context;
        speed = beam from settings (2). Live typing passes beam=1."""
        if beam is not None:
            return {"beam_size": int(beam), "temperature": 0,
                    "condition_on_previous_text": False,
                    "vad_parameters": {"min_silence_duration_ms": 300}}
        if str(self.settings.get("accuracy_mode", "accuracy")).lower() == "speed":
            return {"beam_size": int(self.settings.get("beam_size", 2)),
                    "temperature": 0, "condition_on_previous_text": False,
                    "vad_parameters": {"min_silence_duration_ms": 300}}
        return {"beam_size": 5, "best_of": 5,
                "temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                "condition_on_previous_text": True,
                # gentler VAD: do not clip a quiet first word
                "vad_parameters": {"threshold": 0.35,
                                   "min_silence_duration_ms": 500,
                                   "speech_pad_ms": 400}}

    def _transcribe_audio(self, audio, beam=None):
        language = self.settings.get("language", "ar")
        if isinstance(language, str) and language.lower() == "auto":
            language = None
        segments, _ = self.model.transcribe(
            preprocess_audio(audio, SAMPLE_RATE), language=language,
            vad_filter=True, without_timestamps=True,
            initial_prompt=self._prompt(), no_speech_threshold=0.6,
            **self._decode_params(beam))
        return "".join(s.text for s in segments).strip()

    def _maybe_clean(self, text):
        if self.settings.get("cleanup_fillers", True):
            text = clean_fillers(text)
        return apply_corrections(text, load_corrections())

    # -- sentence-lock dictation (v5.5, Bola's design) --------------------
    def _drain_new_frames(self):
        """Append newly recorded blocks to the pending (unlocked) audio."""
        blocks = list(self.frames)
        if len(blocks) > self._frames_seen:
            new = np.concatenate(blocks[self._frames_seen:], axis=0).flatten().astype(np.float32)
            self._frames_seen = len(blocks)
            self._pending = new if self._pending is None or len(self._pending) == 0 \
                else np.concatenate([self._pending, new])
        return self._pending

    def _type_sentence(self, raw):
        """Type ONE finished sentence and lock it. Never edited later;
        the only deletion possible is Bola's own explicit voice command
        (امسح الجملة الأخيرة / آخر كلمة)."""
        raw = self._maybe_clean(raw)
        if not raw.strip():
            return
        snippets = load_snippets()
        if raw.strip() in snippets:
            raw = snippets[raw.strip()]
        ops = parse_commands(raw) if self.settings.get("voice_commands", True) else [("text", raw)]
        rendered, self.history = render_ops(ops, list(self.history))
        backspaces = len(rendered) - len(rendered.lstrip("\x08"))
        body = rendered[backspaces:]
        body = post_process(body, self.settings.get("auto_punctuation", True)) if body.strip() else body
        wait_modifiers_released(timeout=0.5)
        if backspaces:
            self.typer.backspace(backspaces)
        if body:
            text = body if body[0] in ".،؟!ء\n" else " " + body
            self.typer.type_text(text)
            self.history.append(body)
            log_history(body)
            self._locked_count += 1
            log("sentence locked #{}: {}".format(self._locked_count, body[:80]))

    def _sentence_loop(self):
        """While recording: whenever Bola pauses, cut that sentence,
        transcribe ONLY it, type it, lock it. Cost per sentence is
        constant no matter how long he keeps talking — no re-hearing
        the whole recording, no rewriting, light on the GPU."""
        while not self._sentence_stop.wait(0.25):
            try:
                if self.state != "recording":
                    continue
                pending = self._drain_new_frames()
                if pending is None or len(pending) == 0:
                    continue
                cut = find_sentence_cut(pending)
                if cut is None:
                    # Long pure silence: drop it so pending never grows.
                    if len(pending) > 4 * SAMPLE_RATE:
                        self._pending = pending[-SAMPLE_RATE // 2:]
                    continue
                chunk, self._pending = pending[:cut], pending[cut:]
                t0 = time.time()
                raw = self._transcribe_audio(chunk)
                log("sentence chunk {:.1f}s transcribed in {:.1f}s".format(
                    len(chunk) / SAMPLE_RATE, time.time() - t0))
                self._type_sentence(raw)
            except Exception as exc:
                log("sentence-lock hiccup (continuing): {}".format(exc))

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
            self._pending = None
            self._frames_seen = 0
            self._locked_count = 0
            try:
                self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                                             dtype="float32", callback=self._cb)
                self.stream.start()
            except Exception as exc:
                print("Could not start recording: {}".format(exc), flush=True)
                beep(self.settings, "error")
                with self.lock: self.state = "idle"
                return
            self._sentence_stop.clear()
            self._sentence_thread = threading.Thread(target=self._sentence_loop, daemon=True)
            self._sentence_thread.start()
            print("● recording (sentence-lock)… each sentence types when you pause", flush=True)
        else:
            beep(self.settings, "stop")
            if self.stream is not None:
                try:
                    self.stream.stop(); self.stream.close()
                except Exception:
                    pass
                self.stream = None
            threading.Thread(target=self._finish, daemon=True).start()

    def _finish(self):
        """Stop pressed: let the sentence worker finish its current
        sentence, then flush whatever tail remains as the last sentence.
        Locked sentences are never re-transcribed or edited."""
        try:
            self._sentence_stop.set()
            if self._sentence_thread is not None:
                self._sentence_thread.join(timeout=30)
                self._sentence_thread = None
            pending = self._drain_new_frames()
            self.frames = []
            self._pending = None
            if pending is not None and len(pending) >= SAMPLE_RATE // 4:
                print("… transcribing last sentence …", flush=True)
                raw = self._transcribe_audio(pending)
                if raw:
                    self._type_sentence(raw)
            if self._locked_count == 0:
                print("Nothing was recognized. Try again, closer to the mic.", flush=True)
            else:
                print("✓ done: {} sentence(s) locked".format(self._locked_count), flush=True)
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
        tk.Label(self.root, text="Ctrl+Alt+D للإملاء — كل جملة بتتكتب وتتقفل لما تسكت لحظة  •  Ctrl+Alt+V للحافظة\nدوس على أي حاجة عشان تدخلها في البرنامج اللي كنت فيه، ودوس مرتين للتثبيت 📌",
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
        self.settings["cleanup_fillers"] = bool(self.var_clean.get())
        self.settings["accuracy_mode"] = self.var_mode.get()
        self.settings["settings_version"] = 550
        save_settings(self.settings)
        set_autostart(self.settings["autostart"])
        log("options saved: beep={} autostart={}".format(
            self.settings["beep"], self.settings["autostart"]))

    def run(self):
        self.root.mainloop()



def main():
    global UI
    settings = load_settings()
    load_history_file()
    app = SimpleDictation(settings)
    hotkey_str = str(settings.get("hotkey", "ctrl+alt+d"))
    clip_hotkey = str(settings.get("clipboard_hotkey", "ctrl+alt+v"))
    smoke = "--smoke" in sys.argv
    log("BolaBoard v5.5.0 starting; hotkey={} clipboard={}".format(hotkey_str, clip_hotkey))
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
    bindings[hotkey_str] = app.toggle
    if UI is not None:
        bindings[clip_hotkey] = UI.show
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
