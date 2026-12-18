# OSCE AI-Assisted Grading — install guide (macOS)

This app runs **entirely on your Mac**. Recordings, transcripts and grades never leave the
computer. It suggests scores against the counseling rubric; you review and decide the final grade.

You only do the install **once**. After that you just double-click **Start OSCE Grading**.

---

## Before you start

- A Mac with an **Apple Silicon** chip (M1/M2/M3/M4) running a recent macOS.
- About **10 GB** of free disk space and an internet connection for the install.
- The install downloads large files (PyTorch and a 4.7 GB AI model), so allow **15–30 minutes**.

---

## Step 1 — Unzip

Double-click **OSCE_Grading.zip**. You get a folder called **OSCE_Grading**.
Move it somewhere you like (for example your **Applications** folder or the Desktop).
Open the folder.

## Step 2 — Run the installer

1. **Right-click** (or Control-click) **install.command** and choose **Open**.
2. macOS will warn that it is from an unidentified developer — click **Open** again.
   (This is normal; it only happens because the file came from a download.)
3. A black Terminal window opens and shows progress. Leave it running.

The installer sets up everything automatically:
- Python 3.12 (if your Mac does not already have it — it may use Homebrew),
- the program's libraries,
- **Ollama** and the **llama3.1:8b** grading model,
- it will ask you once for a free **Hugging Face token** (see Step 3).

When it finishes it prints **"Install complete."** You can close that window.

## Step 3 — Hugging Face token (asked during Step 2)

The speaker-separation step uses a free model that requires a token:

1. Make a free account at **https://huggingface.co**
2. Accept the model terms at **https://huggingface.co/pyannote/speaker-diarization-3.1**
3. Create a token at **https://huggingface.co/settings/tokens** (a "Read" token is enough)
4. Paste it when the installer asks.

> Missed it or want to change it later? Create a plain text file named **.env** inside the
> **app** folder containing one line: `HF_TOKEN=your_token_here` (there is an **.env.example**
> you can copy).

---

## Running the app

Double-click **Start OSCE Grading**. (The first time, right-click → **Open**, like Step 2.)

- A Terminal window opens and your web browser shows the app at **http://127.0.0.1:8000**.
- **Keep the Terminal window open** while you use the app. **Close it to stop the app.**

In the app:
1. **Recordings** — drag in a recording, optionally type the student's name and the station's
   medication, then press **Process**. The stages run one at a time.
2. **Review** — each criterion shows the AI's suggested score with the evidence (click a timestamp
   to hear it). The AI scores are pre-filled; change only the ones you disagree with, then
   **Publish final grade**.
3. **Export** — on the Recordings page, **Export all student scores** gives you an Excel or PDF.

> **Speed:** grading one recording takes roughly **50 minutes** on the processor (there is no
> graphics-card acceleration in this build). You can queue several and leave it running.

---

## Troubleshooting

- **"Python 3.12 is required"** — let the installer install it, or install Homebrew
  (https://brew.sh) and run `brew install python@3.12`, then run the installer again.
  The app is built for Python 3.12 and will not run on 3.11 or 3.13.
- **The app page does not open** — wait a minute after starting (the first launch is slow), then
  open **http://127.0.0.1:8000** in your browser yourself.
- **"HF_TOKEN is missing"** when processing — add the token as in Step 3 and process again.
- **Grading fails or says the model is unavailable** — make sure **Ollama** is running
  (open the Ollama app once), then try again.
- **"Address already in use"** — the app is already running in another window; use that one, or
  close it and start again.
- **macOS keeps blocking a .command file** — right-click it and choose **Open** the first time.

---

## Privacy

Everything runs locally. The only outbound network use during normal running is looking up drug
brand/generic names by sending **single medication terms** (no names, transcripts or recordings)
to the public U.S. National Library of Medicine RxNorm service.

Please see **NOTICE.txt** — this is the author's software, provided free for your use; kindly do
not copy or redistribute it.
