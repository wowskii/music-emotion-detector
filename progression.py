"""From chord events to chord progressions.

Step 1: put chords on a bar grid  -> chords_to_bars()
Step 2: key-relative Roman numerals -> roman_numeral(), add_numerals()
Step 3: find repeating progressions (TODO)
"""
from collections import Counter

import numpy as np

from utilities import NOTE_NAMES, chord_in_key


def beat_labels(events, beat_times):
    """One chord label per beat: the event covering the middle of that beat ('N' if none).
    Works for quantized and unquantized events, since both carry 'start'/'end' in seconds."""
    beat_times = np.asarray(beat_times, dtype=float)
    if len(beat_times) < 2:
        return []
    mids = (beat_times[:-1] + beat_times[1:]) / 2  # one midpoint per beat interval
    labels = ['N'] * len(mids)
    for event in events:
        covered = np.where((mids >= event['start']) & (mids < event['end']))[0]
        for b in covered:
            labels[b] = event['label']
    return labels


def find_downbeat_offset(labels, beats_per_bar=4):
    """Guess which beat is beat 1 of a bar (librosa only gives beats, not downbeats).
    Pick the offset where the most chord changes land on a bar start.
    Ties go to the smallest offset; an offset 2 vs 0 confusion is possible when chords
    change every half bar. A real downbeat tracker (madmom) would remove the guesswork."""
    changes = [b for b in range(1, len(labels)) if labels[b] != labels[b - 1]]
    scores = [sum((b - offset) % beats_per_bar == 0 for b in changes)
              for offset in range(beats_per_bar)]
    return int(np.argmax(scores))


def _majority(segment, prefer=None):
    """Most frequent label in a list of beat labels.
    Ties go to `prefer` if it is among them, otherwise to the earliest one."""
    counts = Counter(segment)
    best = max(counts.values())
    if prefer is not None and counts.get(prefer) == best:
        return prefer
    return next(lbl for lbl in segment if counts[lbl] == best)


def chords_to_bars(events, beat_times, beats_per_bar=4, downbeat_offset=None):
    """Group chord events into bars.

    Each bar holds one chord, or two when it is split half/half (even meters only).
    Chords lasting a single beat inside a bar are treated as detection noise.

    Return: list of {'bar': n, 'start': s, 'end': s, 'chords': ['F#:min'] or ['E:maj', 'D:maj']}
    Beats before the first downbeat (a pickup) are skipped.
    """
    beat_times = np.asarray(beat_times, dtype=float)
    labels = beat_labels(events, beat_times)
    if not labels:
        return []
    if downbeat_offset is None:
        downbeat_offset = find_downbeat_offset(labels, beats_per_bar)

    half = beats_per_bar // 2 if beats_per_bar % 2 == 0 else None
    bars = []
    for first in range(downbeat_offset, len(labels), beats_per_bar):
        segment = labels[first:first + beats_per_bar]
        if len(segment) < max(beats_per_bar // 2, 1):
            break  # drop a trailing fragment shorter than half a bar

        if half is not None and len(segment) == beats_per_bar:
            # A tied half (e.g. [Bm, E] in E E Bm E) goes to the bar's overall chord,
            # so a one-beat glitch doesn't create a fake split bar.
            whole = _majority(segment)
            chords = [_majority(segment[:half], whole), _majority(segment[half:], whole)]
            if chords[0] == chords[1]:
                chords = chords[:1]
        else:
            chords = [_majority(segment)]

        last = min(first + beats_per_bar, len(beat_times) - 1)
        bars.append({
            'bar': len(bars),
            'start': float(beat_times[first]),
            'end': float(beat_times[last]),
            'chords': chords,
        })
    return bars


# Step 2: Roman numerals.
# Degrees are numbered against the PARALLEL MAJOR scale in every key, so a numeral
# always means the same interval from the tonic: bVII is a whole step below it,
# whether the song is in major or minor. (Whether the chord belongs to the key is a
# separate question, answered by chord_in_key.)
DEGREE_NAMES = ['I', 'bII', 'II', 'bIII', 'III', 'IV', 'bV', 'V', 'bVI', 'VI', 'bVII', 'VII']

# quality -> (lowercase numeral?, suffix)
NUMERAL_QUALITY = {
    'maj': (False, ''), 'maj7': (False, 'maj7'), 'normal7': (False, '7'),
    'min': (True, ''), 'min7': (True, '7'), 'min9': (True, '9'),
    'dim': (True, '°'),
}


def roman_numeral(label, key):
    """'E:maj' in F# -> 'bVII', 'C#:min7' in F# -> 'v7', 'B:dim' in C -> 'vii°', 'N' -> 'N'.
    `key` is the tonic name, e.g. 'F#'."""
    if label == 'N':
        return 'N'
    root, quality = label.split(':')
    degree = DEGREE_NAMES[(NOTE_NAMES.index(root) - NOTE_NAMES.index(key)) % 12]
    lower, suffix = NUMERAL_QUALITY[quality]
    if lower:
        # lowercase the numeral but keep the flat sign: 'bVII' -> 'bvii'
        accidental = 'b' if degree.startswith('b') else ''
        degree = accidental + degree[len(accidental):].lower()
    return degree + suffix


def add_numerals(bars, key, mode):
    """Add 'numerals' (one per chord) and 'in_key' (all chords diatonic?) to each bar, in place."""
    for bar in bars:
        bar['numerals'] = [roman_numeral(c, key) for c in bar['chords']]
        bar['in_key'] = all(chord_in_key(c, key, mode) for c in bar['chords'])
    return bars


SHORT_QUALITY = {'maj': '', 'min': 'm', 'maj7': 'maj7', 'min7': 'm7',
                 'normal7': '7', 'min9': 'm9', 'dim': 'dim'}


def short_label(label):
    """'F#:min' -> 'F#m', 'G:normal7' -> 'G7', 'N' -> 'N.C.'"""
    if label == 'N':
        return 'N.C.'
    root, quality = label.split(':')
    return root + SHORT_QUALITY.get(quality, quality)


def bars_to_text(bars, bars_per_line=4, key=None):
    """Lead-sheet style text, with a Roman numeral row under each chord row if the bars have them:
        2.95s  | E         | D         | C#m7      | Bm7       |
               | bVII      | bVI       | v7        | iv7       |
    """
    lines = [f"Key: {key[0]} {key[1]}"] if key else []
    for i in range(0, len(bars), bars_per_line):
        row = bars[i:i + bars_per_line]
        cells = [' '.join(short_label(c) for c in bar['chords']).ljust(9) for bar in row]
        lines.append(f"{row[0]['start']:7.2f}s  | " + ' | '.join(cells) + ' |')
        if 'numerals' in row[0]:
            cells = [' '.join(bar['numerals']).ljust(9) for bar in row]
            lines.append(' ' * 10 + '| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)
