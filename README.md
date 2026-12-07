# Group01 — Automatic Music Transcription (Audio → MIDI → Sheet Music)

**IERG4320 / IEMS5726A Course Project**

A runnable data-science application that transcribes piano audio into MIDI and
renders it as sheet music, with full data pipeline, modeling, evaluation and
visualization.

## Quick start

```bash
pip install -r source_code/requirements.txt
streamlit run application/app/app.py
```

To prepare data and train the from-scratch baseline:

```bash
python -m source_code.data_collection.download_data --n-pieces 8
python -m source_code.training.train \
    --segments data/segments/segments.csv --output models/amt-cnn-baseline
python -m source_code.evaluation.evaluate \
    --segments data/segments/segments.csv --backend pretrained \
    --out results/eval_pretrained.csv
```

## Repository layout

```
Group01/
├── source_code/
│   ├── data_collection/      # MAESTRO subset download + audio synthesis
│   ├── preprocessing/        # audio -> log-mel, MIDI -> piano roll / onset targets
│   ├── training/             # CNN transcription model + training + inference pipeline
│   ├── evaluation/           # note-level & frame-level metrics, latency
│   ├── visualization/        # spectrogram, piano roll, training curves, EDA
│   ├── utils/                # audio + MIDI helpers
│   └── requirements.txt
└── application/
    ├── app/app.py            # Streamlit application
    ├── deploy/deploy.md      # deployment / architecture
    ├── assets/               # sample audio / screenshots
    └── model_link.txt        # public pretrained model download links
```

## Data-science pipeline (matches the 45% rubric)

1. **Data collection** — real MAESTRO v3 MIDI scores; audio synthesized from
   the MIDI so the score is exact ground truth (reproducible, no 120 GB
   download). Discussed limitation: synthesized audio is cleaner than field
   recordings.
2. **Preprocessing & representation** — 16 kHz mono, log-mel (229 bins),
   MIDI ↔ 88-key piano roll, onset/frame target derivation.
3. **Modeling** — from-scratch CNN (onset + frame heads, BCE) trained on
   MAESTRO segments; compared against pretrained Spotify Basic Pitch.
4. **Evaluation** — note-level P/R/F1 (mir_eval, 50 ms onset tolerance) and
   frame-level accuracy + per-stage latency.
5. **Visualization** — waveform, STFT/mel spectrogram, piano-roll GT-vs-pred,
   onset heatmap, training curves, latency breakdown, model comparison.

## Models (NOT bundled — see application/model_link.txt)

- Pretrained: Spotify Basic Pitch (Apache-2.0)
- Trained baseline: `models/amt-cnn-baseline/model.pt` — public weights at
  https://huggingface.co/qhsopqp/IERG4320project (config.json, history.json and
  model_final.pt are in the same repository; weights are NOT bundled here)
