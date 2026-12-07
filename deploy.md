# Deployment Guide

## Local run (recommended for the demo)

```bash
# 1. create a virtual env
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r source_code/requirements.txt

# 3. (optional) prepare the dataset + train the baseline
python -m source_code.data_collection.download_data --n-pieces 8
python -m source_code.training.train \
    --segments data/segments/segments.csv \
    --output models/amt-cnn-baseline --epochs 10

# 4. launch the app
streamlit run application/app/app.py
```

Open the printed local URL (usually http://localhost:8501).

## Sheet-music PNG / PDF rendering

The app uses a **pure-Python** renderer — no browser or external executable:

`MusicXML -> verovio (SVG) -> svglib + reportlab (PDF) -> PyMuPDF (PNG)`

Install the optional dependencies with:

```bash
pip install verovio svglib reportlab pymupdf
```

A MuseScore 4 / LilyPond CLI fallback also exists in
`source_code/visualization/score_render/staff_render.py` for environments
where verovio is unavailable. If neither renderer is present, the app still
produces a downloadable **MusicXML** plus piano-roll and spectrogram visuals.

## System architecture

```
[ Microphone / Upload ] -> Streamlit frontend
        |
        v
[ Audio preprocessing ] librosa: resample 16k -> mono -> log-mel (229 bins)
        |
        v
[ Transcription model ] Basic Pitch (ONNX)  OR  trained CNN (onset+frame heads)
        |
        v
[ Post-processing ] threshold -> piano roll -> pretty_midi -> .mid
        |
        v
[ Sheet rendering ] music21 -> MusicXML -> verovio+svglib+PyMuPDF -> .png/.pdf
        |
        v
[ UI outputs ] audio player, piano roll, onset heatmap, MIDI/MusicXML/PNG downloads
```

- **Frontend / backend**: Streamlit (single process, in-process model inference).
- **No external database** needed; the app is stateless per request.
- **Model weights**: pretrained Basic Pitch auto-caches locally; the trained
  CNN checkpoint lives under `models/`. Neither is bundled in the submission
  (see `application/model_link.txt`).

## Packaging notes (submission)

- `source_code/` : data-science pipeline code (this folder).
- `application/` : the Streamlit app + deploy notes + `model_link.txt`.
- Trained model files and the demo video are NOT inside the zip — they are
  uploaded separately / linked publicly (see `model_link.txt`).
