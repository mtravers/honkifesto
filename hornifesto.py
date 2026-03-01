#!/usr/bin/env python3
"""
Hornifesto — protest audio analyzer.
Detects and counts acoustic events (honks, sirens, chants, crowd noise)
in recordings of street protests.

Usage:
  python hornifesto.py <audio_file> [options]

Examples:
  python hornifesto.py protest.wav
  python hornifesto.py protest.mp3 --window 10 --events honk chant
  python hornifesto.py protest.wav --plot --output results.json
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np

import librosa
import librosa.display
import scipy.signal
import scipy.ndimage
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
import sounddevice as sd


# ---------------------------------------------------------------------------
# Event detectors
# ---------------------------------------------------------------------------

def detect_honks(y: np.ndarray, sr: int, **kw) -> list[dict]:
    """
    Detect car honks by looking for:
      - Short-to-medium transients (0.2 – 3 s)
      - Strong tonal content in 400–1800 Hz (typical car horn range)
      - High spectral flatness within that band (tonal, not noise-like)
    Returns a list of dicts: {start, end, confidence}.
    """
    hop_length = 512
    n_fft = 2048

    # --- Energy envelope ---
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    # --- Band-pass filter to horn frequency range ---
    b, a = scipy.signal.butter(4, [400, 1800], btype="band", fs=sr)
    y_band = scipy.signal.filtfilt(b, a, y)
    rms_band = librosa.feature.rms(y=y_band, frame_length=n_fft, hop_length=hop_length)[0]

    # Ratio of band energy to total energy — high ratio → tonal horn-like sound
    ratio = rms_band / (rms + 1e-9)

    # --- Spectral flatness (low = tonal) ---
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length)[0]

    # --- Score: high band ratio AND low flatness AND reasonable energy ---
    rms_norm = rms / (rms.max() + 1e-9)
    score = ratio * (1 - flatness) * rms_norm

    # Smooth and threshold
    score_smooth = scipy.ndimage.uniform_filter1d(score, size=5)
    threshold = np.percentile(score_smooth, 85)
    binary = score_smooth > threshold

    # Group consecutive frames into events and apply duration filter
    events = _frames_to_events(binary, times, min_dur=0.15, max_dur=4.0)

    # Attach per-event confidence
    for ev in events:
        mask = (times >= ev["start"]) & (times <= ev["end"])
        ev["confidence"] = float(np.mean(score_smooth[mask])) if mask.any() else 0.0

    # Normalise confidence to [0, 1]
    if events:
        max_conf = max(e["confidence"] for e in events) or 1.0
        for ev in events:
            ev["confidence"] = round(ev["confidence"] / max_conf, 3)

    # Keep only top-confidence events (drop bottom 25 %)
    if events:
        cutoff = np.percentile([e["confidence"] for e in events], 25)
        events = [e for e in events if e["confidence"] >= cutoff]

    return events


def detect_chants(y: np.ndarray, sr: int, **kw) -> list[dict]:
    """
    Detect crowd chanting by looking for:
      - Rhythmic periodicity in the onset envelope
      - Sustained mid-frequency energy (200–3000 Hz)
      - Events lasting at least 2 s
    """
    hop_length = 512
    n_fft = 2048

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=hop_length)

    # Rhythmic strength via autocorrelation of onset envelope
    # We look for peaks at lags corresponding to 60–180 BPM (0.33–1.0 s)
    lag_min = int(sr / hop_length * 0.33)
    lag_max = int(sr / hop_length * 1.0)

    window_frames = int(sr / hop_length * 4)  # 4-second sliding window
    rhythm_score = np.zeros(len(onset_env))

    for i in range(0, len(onset_env) - window_frames, window_frames // 4):
        chunk = onset_env[i: i + window_frames]
        if len(chunk) < lag_max:
            continue
        corr = np.correlate(chunk - chunk.mean(), chunk - chunk.mean(), mode="full")
        corr = corr[len(corr) // 2:]
        peak = corr[lag_min:lag_max].max() / (corr[0] + 1e-9)
        rhythm_score[i: i + window_frames] = np.maximum(
            rhythm_score[i: i + window_frames], peak
        )

    # Also weight by mid-band energy
    b, a = scipy.signal.butter(4, [200, 3000], btype="band", fs=sr)
    y_mid = scipy.signal.filtfilt(b, a, y)
    rms_mid = librosa.feature.rms(y=y_mid, frame_length=n_fft, hop_length=hop_length)[0]
    rms_norm = rms_mid / (rms_mid.max() + 1e-9)

    score = rhythm_score * rms_norm
    score_smooth = scipy.ndimage.uniform_filter1d(score, size=10)
    threshold = max(np.percentile(score_smooth, 80), 0.05)
    binary = score_smooth > threshold

    events = _frames_to_events(binary, times, min_dur=2.0, max_dur=60.0)
    for ev in events:
        mask = (times >= ev["start"]) & (times <= ev["end"])
        ev["confidence"] = round(float(np.mean(score_smooth[mask])), 3) if mask.any() else 0.0

    if events:
        max_conf = max(e["confidence"] for e in events) or 1.0
        for ev in events:
            ev["confidence"] = round(ev["confidence"] / max_conf, 3)

    return events


def detect_sirens(y: np.ndarray, sr: int, **kw) -> list[dict]:
    """
    Detect sirens by looking for frequency sweeps (warbling) in 500–2000 Hz.
    Uses a short-time spectrogram and tracks the dominant frequency trajectory.
    """
    hop_length = 512
    n_fft = 2048

    D = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(D.shape[1]), sr=sr, hop_length=hop_length)

    # Focus on siren frequency band
    band_mask = (freqs >= 500) & (freqs <= 2000)
    D_band = D[band_mask, :]
    freqs_band = freqs[band_mask]

    # Dominant frequency per frame within band
    dom_freq = freqs_band[np.argmax(D_band, axis=0)]
    dom_freq_smooth = scipy.ndimage.uniform_filter1d(dom_freq, size=5)

    # Frequency sweep rate (Hz/s) — sirens sweep rapidly
    df_dt = np.abs(np.gradient(dom_freq_smooth, times))

    # Band energy
    band_energy = D_band.mean(axis=0)
    energy_norm = band_energy / (band_energy.max() + 1e-9)

    # Score: high sweep rate AND high band energy
    score = np.tanh(df_dt / 200) * energy_norm
    score_smooth = scipy.ndimage.uniform_filter1d(score, size=8)
    threshold = max(np.percentile(score_smooth, 85), 0.02)
    binary = score_smooth > threshold

    events = _frames_to_events(binary, times, min_dur=0.5, max_dur=30.0)
    for ev in events:
        mask = (times >= ev["start"]) & (times <= ev["end"])
        ev["confidence"] = round(float(np.mean(score_smooth[mask])), 3) if mask.any() else 0.0

    if events:
        max_conf = max(e["confidence"] for e in events) or 1.0
        for ev in events:
            ev["confidence"] = round(ev["confidence"] / max_conf, 3)

    return events


def detect_crowd_noise(y: np.ndarray, sr: int, **kw) -> list[dict]:
    """
    Detect sustained crowd noise (cheering, booing, general commotion) using:
      - High broadband energy
      - Low spectral flatness (crowd is not pure noise)
      - Sustained duration (> 1 s)
    """
    hop_length = 512
    n_fft = 2048

    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length)[0]

    rms_norm = rms / (rms.max() + 1e-9)
    # Crowd noise is loud but not maximally flat (has structure)
    score = rms_norm * (1 - flatness * 0.5)
    score_smooth = scipy.ndimage.uniform_filter1d(score, size=8)
    threshold = np.percentile(score_smooth, 70)
    binary = score_smooth > threshold

    events = _frames_to_events(binary, times, min_dur=1.0, max_dur=120.0)
    for ev in events:
        mask = (times >= ev["start"]) & (times <= ev["end"])
        ev["confidence"] = round(float(np.mean(score_smooth[mask])), 3) if mask.any() else 0.0

    if events:
        max_conf = max(e["confidence"] for e in events) or 1.0
        for ev in events:
            ev["confidence"] = round(ev["confidence"] / max_conf, 3)

    return events


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DETECTORS = {
    "honk": detect_honks,
    "chant": detect_chants,
    "siren": detect_sirens,
    "crowd": detect_crowd_noise,
}


def _frames_to_events(
    binary: np.ndarray,
    times: np.ndarray,
    min_dur: float = 0.0,
    max_dur: float = float("inf"),
) -> list[dict]:
    """Convert a binary frame mask to a list of time-span events."""
    events = []
    in_event = False
    start = 0.0
    for i, active in enumerate(binary):
        if active and not in_event:
            start = float(times[i])
            in_event = True
        elif not active and in_event:
            end = float(times[i])
            dur = end - start
            if min_dur <= dur <= max_dur:
                events.append({"start": round(start, 3), "end": round(end, 3), "duration": round(dur, 3)})
            in_event = False
    if in_event:
        end = float(times[-1])
        dur = end - start
        if min_dur <= dur <= max_dur:
            events.append({"start": round(start, 3), "end": round(end, 3), "duration": round(dur, 3)})
    return events


def count_in_windows(events: list[dict], total_duration: float, window: float) -> list[dict]:
    """Count events that start within each time window."""
    windows = []
    t = 0.0
    while t < total_duration:
        t_end = min(t + window, total_duration)
        count = sum(1 for e in events if t <= e["start"] < t_end)
        windows.append({"start": round(t, 1), "end": round(t_end, 1), "count": count})
        t = t_end
    return windows


def format_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

COLORS = {
    "honk": "#e74c3c",
    "chant": "#3498db",
    "siren": "#f39c12",
    "crowd": "#2ecc71",
}


def plot_results(
    y: np.ndarray,
    sr: int,
    all_events: dict[str, list[dict]],
    window_counts: dict[str, list[dict]],
    output_path: str | None = None,
):
    n_event_types = len(all_events)
    fig_rows = 2 + n_event_types
    fig, axes = plt.subplots(fig_rows, 1, figsize=(16, 3 * fig_rows), sharex=False)
    fig.suptitle("Protest Audio Analysis", fontsize=14, fontweight="bold")

    total_dur = len(y) / sr
    time_ax = np.linspace(0, total_dur, len(y))

    # --- Waveform ---
    ax = axes[0]
    ax.plot(time_ax, y, color="#555", linewidth=0.4, alpha=0.8)
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform")
    ax.set_xlim(0, total_dur)

    # Overlay event spans on waveform
    for etype, events in all_events.items():
        color = COLORS.get(etype, "purple")
        for ev in events:
            ax.axvspan(ev["start"], ev["end"], alpha=0.2, color=color, label=None)

    # Legend
    patches = [mpatches.Patch(color=COLORS.get(t, "purple"), alpha=0.5, label=t) for t in all_events]
    if patches:
        ax.legend(handles=patches, loc="upper right", fontsize=8)

    # --- Spectrogram ---
    ax = axes[1]
    hop = 512
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y, hop_length=hop)), ref=np.max)
    librosa.display.specshow(D, sr=sr, hop_length=hop, x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    ax.set_title("Mel Spectrogram")
    ax.set_ylabel("Frequency (Hz)")

    # --- Per-event-type window count bars ---
    for i, (etype, windows) in enumerate(window_counts.items()):
        ax = axes[2 + i]
        starts = [w["start"] for w in windows]
        counts = [w["count"] for w in windows]
        widths = [w["end"] - w["start"] for w in windows]
        color = COLORS.get(etype, "purple")
        ax.bar(starts, counts, width=widths, align="edge", color=color, alpha=0.75, edgecolor="white")
        ax.set_ylabel("Count")
        ax.set_title(f"{etype.capitalize()} events per window")
        ax.set_xlim(0, total_dur)
        ax.yaxis.get_major_locator().set_params(integer=True)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {output_path}")
    else:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Synchronized playback + visualization
# ---------------------------------------------------------------------------

def play_visualize(y: np.ndarray, sr: int, all_events: dict[str, list[dict]]):
    """Play audio while showing a synchronized waveform + event-lane visualization."""
    total_dur = len(y) / sr
    event_types = list(all_events.keys())
    n_rows = 1 + len(event_types)

    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 2.5 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]
    fig.suptitle("▶  00:00  /  " + format_time(total_dur), fontsize=12)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.08, hspace=0.35)

    time_ax = np.linspace(0, total_dur, len(y))

    # --- Waveform row ---
    ax_wave = axes[0]
    ax_wave.plot(time_ax, y, color="#555", linewidth=0.3, alpha=0.7)
    ax_wave.set_xlim(0, total_dur)
    ax_wave.set_ylabel("Amp", fontsize=8)
    ax_wave.set_title("Waveform", fontsize=9, pad=3)
    ax_wave.tick_params(labelsize=7)
    for etype, events in all_events.items():
        color = COLORS.get(etype, "purple")
        for ev in events:
            ax_wave.axvspan(ev["start"], ev["end"], alpha=0.18, color=color)

    # --- Event lane rows ---
    for i, etype in enumerate(event_types):
        ax = axes[1 + i]
        color = COLORS.get(etype, "purple")
        events = all_events[etype]
        bars = [(ev["start"], ev["end"] - ev["start"]) for ev in events]
        if bars:
            ax.broken_barh(bars, (0.1, 0.8), facecolors=color, alpha=0.75, edgecolors="none")
        ax.set_xlim(0, total_dur)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_title(f"{etype.capitalize()} ({len(events)} event{'s' if len(events) != 1 else ''})",
                     fontsize=9, pad=3)
        ax.tick_params(labelsize=7)

    axes[-1].set_xlabel("Time (s)", fontsize=9)

    # --- Playhead lines ---
    playheads = [ax.axvline(0, color="red", lw=1.5, alpha=0.9, zorder=10) for ax in axes]

    # --- Audio playback state ---
    current_sample = [0]
    done = [False]
    y_f32 = y.astype(np.float32)

    def _callback(outdata, frames, time_info, status):
        start = current_sample[0]
        end = min(start + frames, len(y_f32))
        chunk = y_f32[start:end]
        outdata[: len(chunk), 0] = chunk
        if len(chunk) < frames:
            outdata[len(chunk) :] = 0
            done[0] = True
            raise sd.CallbackStop()
        current_sample[0] = end

    stream = sd.OutputStream(
        samplerate=sr, channels=1, callback=_callback, dtype="float32"
    )

    ani_holder = [None]

    def _update(_frame):
        t = current_sample[0] / sr
        for ph in playheads:
            ph.set_xdata([t])
        fig.suptitle(f"▶  {format_time(t)}  /  {format_time(total_dur)}", fontsize=12)
        if done[0]:
            ani_holder[0].event_source.stop()
            fig.suptitle(f"⏹  {format_time(total_dur)}  /  {format_time(total_dur)}", fontsize=12)
        return playheads

    ani = FuncAnimation(fig, _update, interval=40, blit=True, cache_frame_data=False)
    ani_holder[0] = ani

    with stream:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze audio recordings of protests for acoustic events.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("audio", help="Path to audio file (WAV, MP3, FLAC, OGG, …)")
    parser.add_argument(
        "--events",
        nargs="+",
        default=["honk"],
        choices=list(DETECTORS.keys()),
        metavar="EVENT",
        help=f"Event types to detect. Choices: {', '.join(DETECTORS)}. Default: honk",
    )
    parser.add_argument(
        "--window",
        type=float,
        default=30.0,
        metavar="SECONDS",
        help="Time window size in seconds for counting events (default: 30)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Show an interactive plot (or save with --plot-output)",
    )
    parser.add_argument(
        "--plot-output",
        metavar="FILE",
        help="Save plot to this image file instead of showing interactively",
    )
    parser.add_argument(
        "--output",
        metavar="FILE",
        help="Save full results as JSON to this file",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Play audio with a synchronized real-time event visualization",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=None,
        metavar="HZ",
        help="Resample audio to this sample rate (default: native rate, capped at 22050 Hz)",
    )
    args = parser.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        sys.exit(f"Error: file not found: {audio_path}")

    # --- Load audio ---
    target_sr = args.sr or 22050
    print(f"Loading {audio_path.name}  (target SR: {target_sr} Hz) …")
    y, sr = librosa.load(str(audio_path), sr=target_sr, mono=True)
    total_dur = len(y) / sr
    print(f"  Duration : {format_time(total_dur)} ({total_dur:.1f} s)")
    print(f"  Sample rate: {sr} Hz")
    print()

    # --- Detect events ---
    all_events: dict[str, list[dict]] = {}
    window_counts: dict[str, list[dict]] = {}

    for etype in args.events:
        detector = DETECTORS[etype]
        print(f"Detecting {etype}s …")
        events = detector(y, sr)
        all_events[etype] = events
        windows = count_in_windows(events, total_dur, args.window)
        window_counts[etype] = windows

        print(f"  Found {len(events)} {etype} event(s)")
        if events:
            print(f"  {'Start':>10}  {'End':>10}  {'Dur (s)':>8}  {'Conf':>6}")
            print(f"  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*6}")
            for ev in events:
                print(
                    f"  {format_time(ev['start']):>10}  {format_time(ev['end']):>10}"
                    f"  {ev['duration']:>8.2f}  {ev.get('confidence', '?'):>6}"
                )
        print()

    # --- Window summary ---
    print("=" * 60)
    print(f"EVENT COUNTS PER {args.window:.0f}-SECOND WINDOW")
    print("=" * 60)
    # Build unified window list
    all_windows_starts = sorted(
        {w["start"] for wins in window_counts.values() for w in wins}
    )
    header = f"{'Window':^15}" + "".join(f"  {t.capitalize():^8}" for t in args.events)
    print(header)
    print("-" * len(header))
    for ws in all_windows_starts:
        row = f"{format_time(ws):>7} – {format_time(ws + args.window):<7}"
        for etype in args.events:
            wins = window_counts[etype]
            cnt = next((w["count"] for w in wins if w["start"] == ws), 0)
            row += f"  {cnt:^8}"
        print(row)
    print()

    # --- Totals ---
    print("TOTALS")
    for etype in args.events:
        print(f"  {etype.capitalize():12}: {len(all_events[etype])}")

    # --- JSON output ---
    results = {
        "file": str(audio_path),
        "duration_s": round(total_dur, 2),
        "sample_rate": sr,
        "window_s": args.window,
        "events": all_events,
        "window_counts": window_counts,
    }
    if args.output:
        out_path = Path(args.output)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nResults saved to {out_path}")

    # --- Plot ---
    if args.plot or args.plot_output:
        plot_results(y, sr, all_events, window_counts, output_path=args.plot_output)

    # --- Synchronized playback ---
    if args.play:
        play_visualize(y, sr, all_events)

    return results


if __name__ == "__main__":
    main()
