import numpy as np
import librosa as lb


# Normalise templates by dividing by the number of active notes, so that the probabilities are more balanced
maj_template  = np.array([1,0,0, 0,1,0, 0,1,0, 0,0,0]) / 3.0
maj7_template = np.array([1,0,0, 0,1,0, 0,1,0, 0,0,1]) / 4.0
min_template  = np.array([1,0,0, 1,0,0, 0,1,0, 0,0,0]) / 3.0
min7_template = np.array([1,0,0, 1,0,0, 0,1,0, 0,1,0]) / 4.0
normal7_template    = np.array([1,0,0, 0,1,0, 0,1,0, 0,1,0]) / 4.0
min9_template = np.array([1,0,1, 1,0,0, 0,1,0, 0,1,0]) / 5.0  # root, 9th (=2), b3, 5, b7
dim_template = np.array([1,0,0, 1,0,0, 1,0,0, 0,0,0]) / 3.0
N_template    = np.array([1,1,1, 1,1,1, 1,1,1, 1,1,1.]) / 12.0

labels = ['C:maj', 'C#:maj', 'D:maj', 'D#:maj', 'E:maj', 'F:maj',
          'F#:maj', 'G:maj', 'G#:maj', 'A:maj', 'A#:maj', 'B:maj',
          'C:maj7', 'C#:maj7', 'D:maj7', 'D#:maj7', 'E:maj7', 'F:maj7',
          'F#:maj7', 'G:maj7', 'G#:maj7', 'A:maj7', 'A#:maj7', 'B:maj7',
          'C:min', 'C#:min', 'D:min', 'D#:min', 'E:min', 'F:min',
          'F#:min', 'G:min', 'G#:min', 'A:min', 'A#:min', 'B:min',
          'C:min7', 'C#:min7', 'D:min7', 'D#:min7', 'E:min7', 'F:min7',
          'F#:min7', 'G:min7', 'G#:min7', 'A:min7', 'A#:min7', 'B:min7',
          'C:normal7', 'C#:normal7', 'D:normal7', 'D#:normal7', 'E:normal7', 'F:normal7',
          'F#:normal7', 'G:normal7', 'G#:normal7', 'A:normal7', 'A#:normal7', 'B:normal7',
          'C:min9', 'C#:min9', 'D:min9', 'D#:min9', 'E:min9', 'F:min9',
          'F#:min9', 'G:min9', 'G#:min9', 'A:min9', 'A#:min9', 'B:min9',
          'C:dim', 'C#:dim', 'D:dim', 'D#:dim', 'E:dim', 'F:dim',
          'F#:dim', 'G:dim', 'G#:dim', 'A:dim', 'A#:dim', 'B:dim',
          'N']
weights = np.zeros((len(labels), 12), dtype=float)  # 7 chord types x 12 roots + 'N' = 85
for c in range(12):
    weights[c, :] = np.roll(maj_template, c) # c:maj
    weights[c + 12, :] = np.roll(maj7_template, c)  # c:maj7
    weights[c + 24, :] = np.roll(min_template, c)  # c:min
    weights[c + 36, :] = np.roll(min7_template, c)  # c:min7
    weights[c + 48, :] = np.roll(normal7_template, c)  # c:normal7
    weights[c + 60, :] = np.roll(min9_template, c)  # c:min9
    weights[c + 72, :] = np.roll(dim_template, c)  # c:dim
weights[-1, :] = N_template  # 'N' is the last label


NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

MAJOR_SCALE = [0,2,4,5,7,9,11]
MINOR_SCALE = [0,2,3,5,7,8,10]
HARMONIC_MINOR_SCALE = [0,2,3,5,7,8,11]


MAJOR_CHORDS = [':maj', ':min', ':min', ':maj', ':maj', ':min', ':dim']
NATURAL_MINOR_CHORDS = [':min', ':dim', ':maj', ':min', ':min', ':maj', ':maj']
HARMONIC_MINOR_CHORDS = [':min', ':dim', ':maj', ':min', ':maj', ':maj', ':dim']

def allowed_chords(key, mode):
    """Returns a boolean mask for the given key, where True indicates that the chord is in the key."""
    key_index = NOTE_NAMES.index(key)
    allowed_chords = []

    match mode:
        case 'major':
            current_scale = MAJOR_SCALE
            current_chords = MAJOR_CHORDS
        case 'minor':
            current_scale = MINOR_SCALE
            current_chords = NATURAL_MINOR_CHORDS
        case 'harmonic_minor':
            current_scale = HARMONIC_MINOR_SCALE
            current_chords = HARMONIC_MINOR_CHORDS
    
    for i in range(7):
        chord = NOTE_NAMES[(current_scale[i] + key_index) % 12] + current_chords[i]
        allowed_chords.append(chord)

    print(f"Allowed chords for {key} {mode}: {allowed_chords}")
    return allowed_chords


SCALES = {'major': MAJOR_SCALE, 'minor': MINOR_SCALE, 'harmonic_minor': HARMONIC_MINOR_SCALE}


def chord_in_key(label, key, mode):
    """True if every note of the chord belongs to the key's scale.
    e.g. G:normal7 (G B D F) is in C major, G:maj7 (G B D F#) is not."""
    if label == 'N':
        return True
    key_index = NOTE_NAMES.index(key)
    scale_pcs = {(key_index + step) % 12 for step in SCALES[mode]}
    return all(NOTE_NAMES.index(n) in scale_pcs for n in chord_notes(label))


def key_bias_vector(key, mode, in_key_boost=1.0, out_key_penalty=1e-3):
    """Returns a vector with one entry per label, where each element corresponds to a chord. Chords in the key are boosted, while chords out of the key are penalized."""
    return np.array([in_key_boost if chord_in_key(lbl, key, mode) else out_key_penalty
                     for lbl in labels])

def process_chroma(chromagram, keep_top=0):

    #thinking of phasing out this "keep_top" thing, let's see if i need it

    chroma_filter = np.minimum(chromagram,
                           lb.decompose.nn_filter(chromagram,
                                                       aggregate=np.median,
                                                       metric='cosine'))
    if keep_top == 0:
        return chroma_filter
    chroma_smooth = np.zeros_like(chroma_filter)
    top3_idx = np.argpartition(chroma_filter, -keep_top, axis=0)[-keep_top:, :]
    cols = np.arange(chroma_filter.shape[1])
    chroma_smooth[top3_idx, cols] = chroma_filter[top3_idx, cols]

    return chroma_smooth


def separate_song_stems(path, output_dir='data/separated', model_name='htdemucs', device=None):
    """Separates a song into stems using Demucs."""
    import demucs
    import demucs.separate
    import demucs.pretrained

    separator = demucs.api.Separator(model_name)

    # Separate the audio file into stems
    origin, separated = separator.separate_audio_file(path)


    for stem, source in separated.items():
        demucs.api.save_audio(source, f"{output_dir}/{stem}.wav", samplerate=separator.samplerate)

    return separated

# separate_song_stems('data/neverender.mp3', output_dir='data/separated/neverender', model_name='htdemucs')


KS_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


FLAT_TO_SHARP = {'Db': 'C#', 'Eb': 'D#', 'Gb': 'F#', 'Ab': 'G#', 'Bb': 'A#'}


def essentia_available():
    try:
        import essentia.standard  # noqa: F401  (no Windows wheels: Linux/macOS/WSL only)
        return True
    except ImportError:
        return False


def detect_key(path):
    """Estimates the global key of a song. Returns (root, 'major' | 'minor').
    Uses Essentia when installed, otherwise Krumhansl-Schmuckler on a librosa chroma."""
    if essentia_available():
        return detect_key_essentia(path)
    return detect_key_ks(path)


def detect_key_essentia(path, profile='edma'):
    """KeyExtractor = framing + spectral peaks + HPCP + Key, run over the whole song.
    'edma' / 'bgate' profiles are tuned for electronic/pop; 'temperley' suits classical."""
    import essentia.standard as es

    audio = es.MonoLoader(filename=path, sampleRate=44100)()
    key, scale, strength = es.KeyExtractor(profileType=profile)(audio)
    key = FLAT_TO_SHARP.get(key, key)
    print(f"Detected key: {key} {scale} (strength {strength:.2f})")
    return key, scale


def detect_key_ks(path):
    """Krumhansl-Schmuckler key estimation on a librosa chroma."""
    y, sr = lb.load(path, mono=True)
    y = lb.effects.harmonic(y)
    chroma = lb.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)

    best, best_score = (NOTE_NAMES[0], 'major'), -np.inf
    for mode, profile in (('major', KS_MAJOR_PROFILE), ('minor', KS_MINOR_PROFILE)):
        for tonic in range(12):
            score = np.corrcoef(chroma, np.roll(profile, tonic))[0, 1]
            if score > best_score:
                best, best_score = (NOTE_NAMES[tonic], mode), score
    return best


# Intervals (in semitones from the root) used to derive the notes shown for each chord type
CHORD_INTERVALS = {
    'maj': [0, 4, 7],
    'maj7': [0, 4, 7, 11],
    'min': [0, 3, 7],
    'min7': [0, 3, 7, 10],
    'normal7': [0, 4, 7, 10],
    'min9': [0, 3, 7, 10, 14],
    'dim': [0, 3, 6],
}


def chord_notes(label):
    """Returns the list of note names (3-4 notes) that make up a chord label, e.g. 'C:maj' -> ['C', 'E', 'G']."""
    if label == 'N':
        return []
    root, chord_type = label.split(':')
    root_index = NOTE_NAMES.index(root)
    intervals = CHORD_INTERVALS.get(chord_type, [])
    return [NOTE_NAMES[(root_index + i) % 12] for i in intervals]