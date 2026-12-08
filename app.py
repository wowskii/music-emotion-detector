import base64
import json
import mimetypes

import spaces

import gradio as gr

from midi import process_audio_file, CHORD_BACKENDS
from progression import bars_to_text
from utilities import NOTE_NAMES, detect_key

KEY_MODES = ["major", "minor", "harmonic_minor"]


def build_chord_player_html(audio_path, events):
    """Embed the audio as a data URI and sync a chord label to its playback time.

    Note: <script> tags inserted through gr.HTML's innerHTML are never executed
    by the browser, so the sync logic is attached via an inline ontimeupdate
    attribute instead, reading the events from a data-events attribute.
    """
    mime = mimetypes.guess_type(audio_path)[0] or "audio/wav"
    with open(audio_path, "rb") as f:
        b64_audio = base64.b64encode(f.read()).decode("utf-8")

    events_json = json.dumps([
        {"label": e["label"], "start": float(e["start"]), "end": float(e["end"])}
        for e in events
    ]).replace("'", "&#39;")

    on_time_update = (
        "var t=this.currentTime;"
        "var evs=JSON.parse(this.dataset.events);"
        "var lbl=document.getElementById('chord-label-display');"
        "var cur='\u2013';"
        "for (var i=0;i<evs.length;i++){"
        "if (t>=evs[i].start && t<evs[i].end){cur=evs[i].label;break;}"
        "}"
        "if(lbl){lbl.innerText=cur;}"
    )

    return f"""
    <div style="display:flex; flex-direction:column; gap:10px; align-items:center;">
        <audio id="chord-audio-player" controls style="width:100%;"
            data-events='{events_json}'
            ontimeupdate="{on_time_update}"
            src="data:{mime};base64,{b64_audio}"></audio>
        <div id="chord-label-display" style="font-size:2.5em; font-weight:bold; min-height:1.4em;">–</div>
    </div>
    """

@spaces.GPU
def run(audio_file, drums_file, bpm, key_root, key_mode, quantize, split_audio, chord_backend):
    if audio_file is None:
        raise gr.Error("Please upload an audio file.")

    key = (key_root, key_mode) if key_root and key_mode else (None, None)
    bpm_value = float(bpm) if bpm else None

    midi_path, events, bars, used_key = process_audio_file(
        audio_file,
        bpm=bpm_value,
        perc_path=drums_file,
        key=key,
        use_quantize=quantize,
        separated=not split_audio,
        chord_backend=chord_backend,
    )

    player_html = build_chord_player_html(audio_file, events)

    return midi_path, player_html, bars_to_text(bars, key=used_key)


def run_key_detection(audio_file):
    if audio_file is None:
        raise gr.Error("Please upload an audio file.")
    root, mode = detect_key(audio_file)
    return root, mode


with gr.Blocks(title="Chord to MIDI Converter") as demo:
    gr.Markdown("# Chord to MIDI Converter")
    gr.Markdown(
        "Upload a song and get back a MIDI file with the detected chord progression."
    )

    with gr.Row():
        audio_input = gr.Audio(
            label="Audio file", type="filepath", sources=["upload"]
        )
        drums_input = gr.Audio(
            label="Drums track (optional)",
            type="filepath",
            sources=["upload"],
        )
    gr.Markdown(
        "If you don't have a separate drums track, enable **Split audio** below "
        "and it will be extracted automatically. May take a few minutes to split."
    )

    with gr.Row():
        bpm_input = gr.Number(
            label="BPM", precision=2, value=None,
            info="Leave empty to auto-detect the tempo.",
        )
        key_root_input = gr.Dropdown(
            choices=NOTE_NAMES, label="Key", value=None,
        )
        key_mode_input = gr.Dropdown(
            choices=KEY_MODES, label="Mode", value=None,
        )
        detect_key_button = gr.Button("Detect key", scale=0)

    with gr.Row():
        quantize_input = gr.Checkbox(
            label="Quantize chords to the beat", value=True,
        )
        split_audio_input = gr.Checkbox(
            label="Split audio (separate stems automatically - slower)",
            value=False,
        )
        chord_backend_input = gr.Dropdown(
            choices=CHORD_BACKENDS, label="Chord detector", value="auto",
            info="auto = Essentia when installed, else chroma templates.",
        )

    convert_button = gr.Button("Convert to MIDI", variant="primary")
    output_file = gr.File(label="Result MIDI file")
    chord_player = gr.HTML(label="Play along with detected chords")
    bars_output = gr.Code(label="Chords per bar", language=None, interactive=False)

    detect_key_button.click(
        fn=run_key_detection,
        inputs=[audio_input],
        outputs=[key_root_input, key_mode_input],
    )

    convert_button.click(
        fn=run,
        inputs=[
            audio_input,
            drums_input,
            bpm_input,
            key_root_input,
            key_mode_input,
            quantize_input,
            split_audio_input,
            chord_backend_input,
        ],
        outputs=[output_file, chord_player, bars_output],
    )


if __name__ == "__main__":
    demo.launch()
