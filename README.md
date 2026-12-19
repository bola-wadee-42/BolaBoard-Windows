# BolaBoard للويندوز — Windows Dictation

![BolaBoard](bolaboard.png) — إملاء صوتي مجاني على الويندوز

A free, fully local dictation tool. Press a shortcut anywhere in Windows,
speak (Egyptian Arabic by default), press it again — and your words are
pasted as text into whatever app is in front of you (Word, browser,
WhatsApp Desktop, anything).

Everything runs on your laptop. No accounts, no keys, no internet needed
after the first model download.

## Install (one time)

Open a terminal in this folder and run:

```
py -m pip install -r requirements.txt
```

## Run

```
py main.py
```

Keep the window open while you use it. Close it (or press Ctrl+C in it)
to quit.

## First run — model download

The first time, the app downloads the speech model (`large-v3-turbo`,
about 1.6 GB) from Hugging Face. The console will say so — just wait for
"Model ready." After that, it works completely offline.

## GPU (RTX 4060)

The app uses your NVIDIA GPU by default — that's what makes the big,
accurate model fast. Good to know:

- Keep your **NVIDIA driver up to date** (GeForce Experience or
  nvidia.com).
- The GPU also needs two NVIDIA libraries — **cuBLAS (CUDA 12)** and
  **cuDNN 9**. They are *not* bundled with the speech engine, and the
  driver alone is not enough. You don't install them by hand:
  `requirements.txt` pulls them in as pip packages
  (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`) and the app registers
  their DLL folders at startup. They are a large one-time download
  (roughly 1 GB together), so the first `pip install` takes a while.
  You still do **not** need the CUDA Toolkit itself.
- If the GPU can't be used for any reason, the app **falls back to the
  CPU automatically** with a smaller model and prints a message saying
  so. Dictation still works — just slower. Nothing crashes.

## How to use

1. Click into the app where you want the text (Word, a chat box, …).
2. Press **Ctrl + Alt + D** — you'll hear a beep and see `● recording…`
3. Speak naturally.
4. Press **Ctrl + Alt + D** again — the text is typed (pasted) for you.

Every result is also saved with its time in `history.txt` in this folder.

## Change settings

Edit `settings.json` (then restart the app):

- `"model"`: `"large-v3-turbo"` (default — best speed/quality on your
  GPU), `"large-v3"` (top quality, a bit slower), or the lighter
  `"small"` / `"base"` / `"tiny"`
- `"device"`: `"auto"` (default — GPU if available, else CPU),
  `"cuda"` to force the GPU, `"cpu"` to force the CPU
- `"compute_type"`: `"auto"` (default — float16 on GPU, int8 on CPU)
- `"language"`: `"ar"` (default) or `"auto"` (detect the language)
- `"hotkey"`: e.g. `"ctrl+alt+d"`, `"ctrl+shift+space"`, `"f9"`
- `"auto_punctuation"`: `true`/`false` — adds only one light mark at the
  end (؟ for a question, . otherwise). It never changes your words.
- `"restore_clipboard"`: `true`/`false` — put back what you had copied
  before, after pasting the dictation.

## Troubleshooting

- **Nothing happens when I press the shortcut:** some laptops block
  global shortcuts for normal apps. Try running the terminal as
  administrator (right-click → Run as administrator), then `py main.py`.
  Or change the `"hotkey"` in `settings.json` to something simpler
  like `"f9"`.
- **No microphone / recording fails:** Windows Settings →
  Privacy & security → Microphone → turn on microphone access.
- **Arabic looks strange in the console window:** that's only the
  console's display — the text pasted into your app is correct.
- **First transcription is slow:** normal — the model loads once when
  the app starts so dictations after that are quick.
