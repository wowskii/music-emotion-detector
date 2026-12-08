import argparse

from midi import process_audio_file, CHORD_BACKENDS
from progression import bars_to_text
from utilities import NOTE_NAMES

KEY_MODES = ["major", "minor", "harmonic_minor"]


def main():
    p = argparse.ArgumentParser(description="Convert an audio file's chords to MIDI.")
    p.add_argument("audio_file")
    p.add_argument("--drums", default=None, help="optional drums track")
    p.add_argument("--bpm", type=float, default=None, help="default: auto-detect")
    p.add_argument("--key", choices=NOTE_NAMES, default=None)
    p.add_argument("--mode", choices=KEY_MODES, default=None)
    p.add_argument("--no-quantize", action="store_true")
    p.add_argument("--split-audio", action="store_true", help="separate stems (slower)")
    p.add_argument("--events", action="store_true", help="also print raw chord events")
    p.add_argument("--chords", choices=CHORD_BACKENDS, default="auto", help="chord detector backend")
    args = p.parse_args()

    key = (args.key, args.mode) if args.key and args.mode else (None, None)
    midi_path, events, bars, used_key = process_audio_file(
        args.audio_file,
        bpm=args.bpm,
        perc_path=args.drums,
        key=key,
        use_quantize=not args.no_quantize,
        separated=not args.split_audio,
        chord_backend=args.chords,
    )
    print(f"MIDI written to: {midi_path}")
    if args.events:
        for event in events:
            print(event)
    print()
    print("Chords per bar:")
    print(bars_to_text(bars, key=used_key))


if __name__ == "__main__":
    main()
