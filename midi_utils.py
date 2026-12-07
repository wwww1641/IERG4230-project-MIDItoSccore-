"""MIDI helpers: piano-roll conversion, additive synthesis, I/O.

Conventions
-----------
* Piano range: MIDI notes 21 (A0) .. 108 (C8)  -> 88 keys.
* Piano roll shape: (N_PITCHES=88, T_frames), values are velocity in [0, 1].
* Frame rate: configurable, default 16 kHz / hop 512 -> ~31.25 fps.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

PITCH_MIN = 21   # A0
PITCH_MAX = 108  # C8
N_PITCHES = PITCH_MAX - PITCH_MIN + 1  # 88


def midi_note_to_freq(note: int) -> float:
    """Equal-temperament frequency for a MIDI note (A4=69 -> 440 Hz)."""
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def note_to_index(note: int) -> int:
    """MIDI note -> piano-roll row index."""
    return note - PITCH_MIN


def index_to_note(idx: int) -> int:
    """Piano-roll row index -> MIDI note."""
    return idx + PITCH_MIN


def load_pretty_midi(path: str | Path):
    """Load a MIDI file as a pretty_midi.PrettyMIDI object."""
    import pretty_midi
    return pretty_midi.PrettyMIDI(str(path))


def midi_to_piano_roll(midi_path: str | Path, fps: float = 31.25,
                       velocity: bool = True) -> np.ndarray:
    """Render a MIDI file to a piano-roll array (88, T).

    fps : frames per second for the time axis.
    velocity : if True keep normalised velocity, else binarise to 0/1.
    """
    pm = load_pretty_midi(midi_path)
    end_time = pm.get_end_time()
    n_frames = int(round(end_time * fps)) + 1
    roll = np.zeros((N_PITCHES, n_frames), dtype=np.float32)
    for inst in pm.instruments:
        for note in inst.notes:
            if note.pitch < PITCH_MIN or note.pitch > PITCH_MAX:
                continue
            row = note_to_index(note.pitch)
            f0 = int(round(note.start * fps))
            f1 = int(round(note.end * fps))
            val = (note.velocity / 127.0) if velocity else 1.0
            roll[row, f0:max(f1, f0 + 1)] = np.maximum(roll[row, f0:max(f1, f0 + 1)], val)
    if not velocity:
        roll = (roll > 0).astype(np.float32)
    return roll


def piano_roll_to_midi(roll: np.ndarray, fps: float = 31.25,
                       onset_roll: Optional[np.ndarray] = None,
                       velocity: int = 80,
                       program: int = 0) -> "bytes":
    """Convert a piano roll (88, T) back to a pretty_midi object.

    If ``onset_roll`` is given, note starts are taken from onset positions
    and the frame roll defines note sustains; otherwise each contiguous
    active segment of a pitch becomes one note.
    Returns a pretty_midi.PrettyMIDI instance (use save_midi to write).
    """
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=program)
    roll = (roll > 0.5).astype(np.int32)

    for pitch_idx in range(roll.shape[0]):
        pitch = index_to_note(pitch_idx)
        active = roll[pitch_idx]
        # find contiguous runs
        diff = np.diff(np.concatenate([[0], active, [0]]))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        for s, e in zip(starts, ends):
            t0 = s / fps
            t1 = max((e + 1) / fps, t0 + 1.0 / fps)
            piano.notes.append(pretty_midi.Note(velocity=velocity, pitch=pitch,
                                                 start=t0, end=t1))
    pm.instruments.append(piano)
    return pm


def save_midi(pm, path: str | Path) -> str:
    """Write a pretty_midi object to a .mid file.

    Falls back to mido if pretty_midi.write raises (event_compare bug).
    """
    try:
        pm.write(str(path))
    except Exception:
        import mido
        mid = mido.MidiFile(ticks_per_beat=480)
        track = mido.MidiTrack()
        mid.tracks.append(track)
        try:
            bpm = float(pm.estimate_tempo()) or 120.0
        except Exception:
            bpm = 120.0
        track.append(mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(bpm)))
        if pm.time_signature_changes:
            ts = pm.time_signature_changes[0]
            track.append(mido.MetaMessage('time_signature',
                                          numerator=ts.numerator,
                                          denominator=ts.denominator))
        events = []
        for inst in pm.instruments:
            for note in inst.notes:
                s_tick = int(note.start * mid.ticks_per_beat * bpm / 60)
                e_tick = int(note.end * mid.ticks_per_beat * bpm / 60)
                events.append((s_tick, 'on', note.pitch, note.velocity))
                events.append((e_tick, 'off', note.pitch, 0))
        events.sort(key=lambda e: (e[0], 0 if e[1] == 'off' else 1))
        last = 0
        for tick, kind, pitch, vel in events:
            delta = tick - last
            if kind == 'on':
                track.append(mido.Message('note_on', note=pitch, velocity=vel, time=delta))
            else:
                track.append(mido.Message('note_off', note=pitch, velocity=0, time=delta))
            last = tick
        mid.save(str(path))
    return str(path)


def synthesize_audio_from_midi(midi_path: str | Path, sr: int = 16000,
                               n_harmonics: int = 5,
                               add_decay: bool = True) -> Tuple[np.ndarray, int]:
    """Additive (sine-bank) synthesis of a MIDI file -> waveform.

    This is a dependency-free synthesizer used to create reproducible
    audio from MIDI scores (so the MIDI is the exact ground truth).
    Each note = fundamental + harmonics with an exponential amplitude
    decay envelope.  Quality is intentionally simple/clean; for realistic
    piano timbre use FluidSynth + a soundfont (see report, Challenges).

    Returns (waveform float32 mono, sr).
    """
    pm = load_pretty_midi(midi_path)
    end_time = pm.get_end_time()
    n_samples = int(np.ceil(end_time * sr)) + sr  # +1s tail
    out = np.zeros(n_samples, dtype=np.float32)

    harmonics = np.arange(1, n_harmonics + 1)
    amp_profile = 1.0 / harmonics  # harmonics decay

    for inst in pm.instruments:
        for note in inst.notes:
            if note.pitch < PITCH_MIN or note.pitch > PITCH_MAX:
                continue
            f0 = midi_note_to_freq(note.pitch)
            i0 = int(note.start * sr)
            i1 = min(int(note.end * sr) + int(0.3 * sr), n_samples)  # release tail
            if i1 <= i0:
                continue
            n = i1 - i0
            t = np.arange(n) / sr
            phase = 2 * np.pi * f0 * t
            wave = np.zeros(n, dtype=np.float32)
            for h, a in zip(harmonics, amp_profile):
                wave += a * np.sin(phase * h)
            # ADSR-ish envelope: fast attack, exponential decay/release
            env = np.ones(n, dtype=np.float32)
            atk = min(int(0.005 * sr), n)
            env[:atk] = np.linspace(0, 1, atk)
            if add_decay:
                # decay over sustain + exponential release after note-off
                sus_n = int((note.end - note.start) * sr)
                if sus_n < n:
                    env[sus_n:] *= np.exp(-np.linspace(0, 6, n - sus_n))
                decay_rate = 0.6
                env *= np.exp(-decay_rate * t)
            vel = note.velocity / 127.0
            out[i0:i1] += vel * env * wave / n_harmonics

    # normalise
    peak = np.max(np.abs(out)) + 1e-9
    out = (out / peak) * 0.9
    return out.astype(np.float32), sr


# --------------------------------------------------------------------------- #
# Helpers to build small deterministic MIDI pieces (offline fallback data)
# --------------------------------------------------------------------------- #
def make_test_midi(notes: List[Tuple[int, float, float, int]], path: str | Path,
                   program: int = 0) -> str:
    """Write a tiny MIDI file from a list of (pitch, start, end, velocity)."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=program)
    for pitch, start, end, vel in notes:
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch,
                                           start=start, end=end))
    pm.instruments.append(inst)
    return save_midi(pm, path)
