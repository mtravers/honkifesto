# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

**Hornifesto** is a single-file Python CLI tool (`hornifesto.py`) that analyzes audio recordings of street protests, detecting and counting acoustic events: honks, sirens, chants, and crowd noise.

## Running the tool

```bash
# Activate the virtualenv first
source venv/bin/activate

# Basic usage (detects honks by default)
python hornifesto.py protest.wav

# Detect multiple event types
python hornifesto.py protest.mp3 --events honk siren chant crowd

# Save results as JSON
python hornifesto.py protest.wav --output results.json

# Show/save a plot
python hornifesto.py protest.wav --plot
python hornifesto.py protest.wav --plot-output analysis.png

# Adjust the time-window size for counting (default: 30 s)
python hornifesto.py protest.wav --window 60
```

## Dependencies

All dependencies live in `venv/` (Python 3.14):
- `librosa` — audio loading, STFT, feature extraction (RMS, spectral flatness, onset strength)
- `numpy`, `scipy` — signal processing (bandpass filters, autocorrelation, smoothing)
- `matplotlib` — waveform + spectrogram + bar-chart plots

Install into the venv with `pip install librosa matplotlib scipy`.

## Architecture

Everything is in `hornifesto.py`. The structure is:

1. **Event detectors** (`detect_honks`, `detect_chants`, `detect_sirens`, `detect_crowd_noise`) — each takes `(y, sr)` numpy arrays and returns `list[dict]` with `{start, end, duration, confidence}` fields.

2. **`DETECTORS` dict** — maps event-type strings (`"honk"`, `"chant"`, `"siren"`, `"crowd"`) to their detector functions. Adding a new event type means adding a function and registering it here.

3. **`_frames_to_events`** — shared helper that converts a binary frame mask (numpy bool array) into time-span event dicts, applying `min_dur`/`max_dur` filters.

4. **`count_in_windows`** — counts events per time window (used for the summary table and bar charts).

5. **`plot_results`** — renders waveform, mel spectrogram, and per-event-type count bar charts.

6. **`main`** — argparse entry point; orchestrates load → detect → summarize → JSON/plot output.

## Detection approach

Each detector follows the same pattern:
- Compute a per-frame **score** using audio features relevant to that event type
- Smooth the score (`scipy.ndimage.uniform_filter1d`)
- Apply a **percentile threshold** to get a binary mask
- Call `_frames_to_events` to group consecutive active frames
- Normalize per-event confidence to [0, 1]

Key frequency bands:
- Honks: 400–1800 Hz (tonal, high band/total energy ratio, low spectral flatness)
- Chants: 200–3000 Hz (rhythmic periodicity via autocorrelation at 60–180 BPM tempos)
- Sirens: 500–2000 Hz (rapid frequency sweeps tracked via dominant-frequency trajectory)
- Crowd: broadband (high energy, moderate spectral structure)

## Output format

JSON output (`--output`) schema:
```json
{
  "file": "path/to/audio",
  "duration_s": 120.0,
  "sample_rate": 22050,
  "window_s": 30.0,
  "events": {
    "honk": [{"start": 5.039, "end": 5.898, "duration": 0.859, "confidence": 0.986}]
  },
  "window_counts": {
    "honk": [{"start": 0.0, "end": 30.0, "count": 3}]
  }
}
```
