# Build Notes — Windows Dictation v1

Built 2026-12-09 on a Linux VM: code written carefully and syntax-checked
(`python3 -m py_compile`), but NOT yet run on a real Windows machine.
Everything Windows-specific below is untested until Bola's first run.

## Design decisions

- **Engine:** faster-whisper, local + offline. Target machine: Lenovo
  Legion 5 Pro (Ryzen 9 7945HX, RTX 4060 8 GB VRAM, 16 GB RAM).
  Default model `large-v3-turbo` on GPU (`device=cuda`,
  `compute_type=float16`) — best speed/quality balance in 8 GB VRAM;
  `large-v3` selectable in settings.json. Language `ar`, `beam_size=1`,
  `vad_filter=True`. Model loads once at startup so dictations aren't
  delayed.
- **Device selection + fallback:** settings `device`/`compute_type`
  default to `auto` (CUDA if `ctranslate2.get_cuda_device_count() > 0`,
  float16 on GPU / int8 on CPU). If the primary load throws for ANY
  reason (no CUDA, old driver, missing DLL, download problem), the app
  prints a clear message and retries with CPU + int8 + `small` model.
  Only if that also fails does it stop — with an explanation, never a
  silent crash. CUDA DLLs (CORRECTED 2026-12-11, before first Windows
  trial): ctranslate2's Windows wheel does NOT bundle cuBLAS/cuDNN, and
  a current driver alone is not enough — faster-whisper's own docs
  require cuBLAS for CUDA 12 + cuDNN 9 for CUDA 12 for GPU execution.
  requirements.txt now installs nvidia-cublas-cu12 and
  nvidia-cudnn-cu12==9.* on win32, and main.py registers
  site-packages/nvidia/*/bin via os.add_dll_directory + PATH before
  importing ctranslate2/faster-whisper. Without this the first trial
  would have fallen back to CPU `small` (worse Arabic) despite the
  RTX 4060.
- **Recording:** sounddevice InputStream, 16 kHz mono float32, chunks
  collected in a callback and concatenated on stop.
- **Hotkey:** pynput `GlobalHotKeys` (chosen over the `keyboard` library
  because it normally works WITHOUT administrator rights). The toggle is
  a small state machine (idle → recording → transcribing); extra presses
  during transcription are ignored. Shortcut is a plain string in
  settings.json (`ctrl+alt+d`) converted to pynput format in code.
- **Insertion:** clipboard-paste, NOT simulated typing — per-character
  typing of Arabic is unreliable (shaping/order), while Ctrl+V pastes
  the final shaped text. Previous clipboard text is saved and restored
  after a short delay (default 0.4 s).
- **Post-processing:** whitespace trim + Altboard's light rule only —
  at most ONE closing mark (؟ if the utterance opens with a question
  word, else `.`), skipped when already punctuated or under two words.
  Words are never rewritten.
- **Feedback:** console status lines + optional winsound beeps
  (guarded import; app still parses/runs conceptually without it).
  No tray icon in v1 — deliberately skipped to keep it simple.
- **History:** every inserted result appended with a timestamp to
  `history.txt` next to main.py.
- **Errors:** missing mic, missing packages, and model download/load
  failure all print a clear message instead of crashing silently.

## Known limitations (v1)

- **Clipboard restore is text-only.** pyperclip can't read/write images
  or files. If the clipboard held an image when you dictate, the image
  can't be restored afterwards (the code clears its own dictation text
  instead of leaving it, but the original image is lost from the
  clipboard — it still exists wherever you copied it from). Fix route
  if it ever matters: pywin32's win32clipboard to snapshot all formats.
- The paste keystroke (Ctrl+V) goes to whatever window has focus at that
  moment — if focus changes mid-dictation, text lands in the new window.
- `vad_filter=True` needs no extra install (faster-whisper bundles the
  VAD model), but if an old faster-whisper version errors on it, set it
  off in code.
- Console display of Arabic depends on the Windows console font/code
  page; inserted text is unaffected.

## Untested on real Windows

- GlobalHotKeys registration without admin on Bola's laptop.
- Mic capture via sounddevice with his actual microphone.
- Ctrl+V insertion into Word / WhatsApp Desktop / browser fields.
- winsound beeps, model download speed, GPU transcription speed of
  `large-v3-turbo` (float16) on the RTX 4060, and whether the CUDA load
  works with the pip-installed cuBLAS/cuDNN DLLs registered by main.py.
- The CPU fallback path actually being exercised (only triggers if the
  GPU load fails).
- Clipboard save/restore timing (0.4 s) against slow apps.

## Deliberately deferred (his pattern: extras after the core works)

- .exe packaging (build only when he asks).
- PixelBoard patch conversion: NOT possible — it's Android/Gboard
  bytecode patches; this app re-creates the dictation experience
  natively on Windows instead.
