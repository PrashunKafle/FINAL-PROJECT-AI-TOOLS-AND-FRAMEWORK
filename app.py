import os
import tempfile
from pathlib import Path

import streamlit as st

from main import generate, load_model, make_midi, render_audio


@st.cache_resource
def get_model(path, modified):
    return load_model(path)


st.title("PianoGen")
st.write("Generate eight bars of piano melody and accompaniment from chords.")
default = "runs/pianogen/best.pt" if Path("runs/pianogen/best.pt").exists() else "runs/smoke/best.pt"
checkpoint = st.text_input("Model checkpoint", os.environ.get("PIANOGEN_CHECKPOINT", default))
if not Path(checkpoint).is_file():
    st.info("Train a model first, then enter the path to best.pt.")
    st.stop()

try:
    model, info = get_model(checkpoint, Path(checkpoint).stat().st_mtime_ns)
except (OSError, ValueError, RuntimeError, KeyError) as error:
    st.error(f"Could not load the checkpoint: {error}")
    st.stop()
if info["purpose"] == "smoke_test":
    st.warning("CPU test model selected. Full training is still needed for musical quality.")

chords = st.text_input("Chord progression", "C G Am F")
tempo = st.slider("Tempo (BPM)", 40, 200, 100)
if st.button("Generate"):
    try:
        with st.spinner("Generating music..."):
            states, _ = generate(model, chords, seed=None)
            with tempfile.TemporaryDirectory() as folder:
                midi_path = Path(folder) / "piano.mid"
                make_midi(states, tempo).write(str(midi_path))
                wav_path, backend = render_audio(midi_path)
                st.session_state["music"] = (midi_path.read_bytes(), wav_path.read_bytes(), backend)
    except (ValueError, RuntimeError, OSError) as error:
        st.error(str(error))

if "music" in st.session_state:
    midi, audio, backend = st.session_state["music"]
    st.audio(audio, format="audio/wav")
    st.caption(backend)
    st.download_button("Download MIDI", midi, "piano.mid", "audio/midi")
    st.download_button("Download audio", audio, "piano.wav", "audio/wav")
