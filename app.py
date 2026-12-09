import html
import io
import json
import os
import re
import tempfile
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import main as engine

st.set_page_config(page_title="PianoGen · Glass Box", page_icon="🎹", layout="wide")
alt.data_transformers.disable_max_rows()

GOLD, TEAL, VIOLET = "#E5BA79", "#58CABB", "#A99AEC"
NOTE_NAMES = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"]
PRESETS = {
    "Pop in C": ("C G Am F", 100),
    "Pop in G": ("G D Em C", 112),
    "Classic pop": ("C Am F G", 90),
    "Minor pop": ("Am F C G", 88),
    "Three chords": ("G C D G", 116),
    "Ballad": ("C Em F G", 82),
    "Jazz cadence": ("Dm7 G7 Cmaj7 Cmaj7", 96),
    "Minor cadence": ("Am Dm E Am", 94),
    "Descending minor": ("Am G F E", 104),
    "Descending bass": ("C G/B Am F", 86),
}

st.markdown("""
<style>
.stApp {background: radial-gradient(ellipse at 75% 0%, #132538 0%, #090f18 58%);}
.block-container {max-width:1500px; padding:2rem 2.5rem 4rem;}
[data-testid="stHeader"] {background:rgba(9,15,24,.8);}
h1,h2,h3 {letter-spacing:-.035em !important;}
h1 {font-size:2.65rem !important; font-weight:700 !important;}
h3 {font-size:1.12rem !important; margin:0 0 .5rem !important;}
[data-testid="stVerticalBlockBorderWrapper"]>div {
 background:linear-gradient(135deg,rgba(21,35,51,.86),rgba(12,22,35,.92));
 border-color:#243348 !important; border-radius:18px !important;}
.eyebrow {font-size:11px; font-weight:700; letter-spacing:.16em; color:#81a4ac;}
.subtle {font-size:14px; color:#92a4b8; line-height:1.6;}
.hero {display:flex; gap:16px; align-items:center; margin-bottom:8px;}
.hero-logo {width:47px;height:47px;border:1px solid #544637;border-radius:13px;
 display:grid;place-items:center;background:linear-gradient(140deg,#463a2b,#161f2c);font-size:25px;}
.hero-title {font-size:31px; font-weight:700; letter-spacing:-1.1px;}
.hero-title span {color:#9bacbd;font-size:15px;font-weight:400;letter-spacing:0;margin-left:12px;}
.pill {display:inline-block;border:1px solid #2a3c4b;border-radius:20px;padding:6px 11px;
 font-size:12px;color:#b9ccd9;background:#12202c;margin:0 5px 5px 0;}
.pill.accent {color:#87d7c6;border-color:#2c514c;background:#142d2d;}
.rack {border:1px solid #2a3c4d;border-radius:16px;padding:17px 19px;
 background:linear-gradient(100deg,#10212a99,#15203299);margin:8px 0 12px;}
.rack-title {display:flex;justify-content:space-between;font-size:11px;letter-spacing:.13em;color:#92b2bc;}
.signal {display:flex;align-items:stretch;gap:12px;margin-top:15px;}
.signal-box {flex:1;border:1px solid #334354;border-radius:11px;padding:10px 11px;background:#101a27;}
.signal-box strong {font-size:13px;color:#e7edf5;display:block;}
.signal-box small {font-size:11px;color:#8da2b8;display:block;margin-top:5px;line-height:1.5;}
.signal-wire {align-self:center;width:15px;height:1px;background:#486872;flex-shrink:0;}
.blocks {display:flex;gap:5px;margin-top:9px;}
.block {flex:1;border:1px solid #325252;border-radius:5px;text-align:center;padding:5px 1px;
 font-size:10px;line-height:1.6;color:#8ad3c6;}
.chord-row {display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:6px;margin:8px 0 14px;}
.chord {border:1px solid #29384b;border-radius:8px;padding:7px 4px;text-align:center;color:#e5ba79;
 background:#111e2d;font-size:13px;font-weight:600;overflow:hidden;text-overflow:ellipsis;}
.chord small {display:block;color:#698198;font-size:10px;font-weight:400;margin-bottom:3px;}
.chord.current {background:#363026;border-color:#ad8b55;}
.step-readout {font-size:22px;font-weight:600;letter-spacing:-.04em;color:#f2e7d6;}
.empty {padding:22px;text-align:center;border:1px dashed #2d3b4e;border-radius:12px;color:#8296ad;}
.stButton>button[kind="primary"] {background:#e2b66f;color:#171a20;border:none;
 min-height:45px;font-weight:650;border-radius:9px;}
.stDownloadButton>button,.stButton>button {border-radius:9px;}
div[data-testid="stMetricValue"] {font-size:23px;}
[data-testid="stCaptionContainer"] {font-size:12px;}
.footer {padding-top:20px;color:#60788e;font-size:12px;border-top:1px solid #213044;margin-top:25px;}
@media(max-width:850px){.block-container{padding:1.3rem 1rem;}
.hero-title span{display:block;margin:4px 0 0;font-size:12px}.signal{gap:6px;}
.signal-wire{width:6px}.signal-box{padding:8px}.chord{font-size:10px}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model(path, modified):
    return engine.load_model(path)


def note_name(pitch):
    return engine.pretty_midi.note_number_to_name(int(pitch))


def chart_style(chart):
    return (chart.configure_view(stroke=None)
            .configure_mark(aria=False)
            .configure_axis(labelColor="#92a6ba", titleColor="#b0c0d1", gridColor="#223145",
                            labelFontSize=11, titleFontSize=11, domain=False, tickColor="#30435a")
            .configure_legend(labelColor="#afc1d3", titleColor="#afc1d3", labelFontSize=11)
            .properties(background="transparent"))


def chord_labels(text):
    symbols = [s for s in re.split(r"[\s,;|\-–—−]+", text.strip()) if s]
    return [symbols[bar % len(symbols)] for bar in range(engine.BARS)] if symbols else ["—"] * engine.BARS


def chords_html(labels, current=None):
    parts = []
    for bar, label in enumerate(labels):
        active = " current" if bar == current else ""
        parts.append(f'<div class="chord{active}"><small>BAR {bar + 1}</small>{html.escape(label)}</div>')
    return '<div class="chord-row">' + "".join(parts) + "</div>"


def piano_events(states, prefix_frames=0):
    events = []
    for role in range(2):
        for pitch in range(engine.PITCHES):
            start = None
            for step in range(len(states) + 1):
                state = int(states[step, role, pitch]) if step < len(states) else 0
                if start is not None and state in (0, 1):
                    boundaries = [start]
                    if role == 0 and start < prefix_frames < step:
                        boundaries.append(prefix_frames)
                    boundaries.append(step)
                    for left, right in zip(boundaries, boundaries[1:]):
                        source = "Your seed" if role == 0 and left < prefix_frames else ("Melody" if role == 0 else "Accompaniment")
                        events.append(dict(start=left, end=right, low=pitch + engine.LOWEST_NOTE - .42,
                                           high=pitch + engine.LOWEST_NOTE + .42, pitch=pitch + engine.LOWEST_NOTE,
                                           note=note_name(pitch + engine.LOWEST_NOTE), source=source,
                                           bar=left // 16 + 1, beats=round((right - left) / 4, 2)))
                    start = None
                if state and start is None:
                    start = step
    return pd.DataFrame(events, columns=["start", "end", "low", "high", "pitch", "note", "source", "bar", "beats"])


def piano_roll(states, prefix_frames=0, cursor=None, height=260):
    notes = piano_events(states, prefix_frames)
    low = max(21, min(45, int(notes.pitch.min()) - 3)) if len(notes) else 45
    high = min(108, max(84, int(notes.pitch.max()) + 3)) if len(notes) else 84
    keys = pd.DataFrame([dict(start=0, end=128, low=p - .5, high=p + .5,
                              black=p % 12 in (1, 3, 6, 8, 10)) for p in range(low, high + 1)])
    x = alt.X("start:Q", scale=alt.Scale(domain=[0, 128]), title="Bar",
              axis=alt.Axis(values=list(range(0, 128, 16)), labelExpr="'' + (datum.value / 16 + 1)", grid=False))
    y = alt.Y("low:Q", scale=alt.Scale(domain=[low - .5, high + .5]), title="MIDI pitch",
              axis=alt.Axis(values=list(range(((low + 11) // 12) * 12, high + 1, 12)), grid=False))
    background = alt.Chart(keys).mark_rect().encode(
        x=x, x2="end:Q", y=y, y2="high:Q",
        color=alt.condition("datum.black", alt.value("#111e2b"), alt.value("#0d1723")))
    melody = alt.Chart(notes).mark_rect(cornerRadius=1.5).encode(
        x=x, x2="end:Q", y=y, y2="high:Q",
        color=alt.Color("source:N", scale=alt.Scale(domain=["Melody", "Accompaniment", "Your seed"],
                        range=[GOLD, TEAL, VIOLET]), legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("note:N", title="Note"), alt.Tooltip("source:N", title="Source"),
                 alt.Tooltip("bar:Q", title="Bar"), alt.Tooltip("beats:Q", title="Length in beats")])
    bars = alt.Chart(pd.DataFrame({"position": list(range(16, 128, 16))})).mark_rule(
        color="#3d5064", opacity=.5).encode(x="position:Q")
    chart = background + bars + melody
    if cursor is not None:
        chart += alt.Chart(pd.DataFrame({"position": [cursor + .5]})).mark_rule(
            color="#f6f3e9", strokeWidth=1.5).encode(x="position:Q")
    return chart_style(chart.properties(height=height, description=
        f"Eight-bar piano roll with {len(notes)} note segments. Gold is melody, teal accompaniment and violet your seed."))


def machine_html(model, trace=None, step=0, label="Ready", note_count=None):
    width, layers, heads = model.settings["d_model"], len(model.layers), model.settings["n_heads"]
    block_cells = []
    for index in range(layers):
        rms = float(np.sqrt(np.mean(trace["layers"][index, step] ** 2))) if trace is not None else None
        value = f"{rms:.2f}" if rms is not None else f"{heads} heads"
        block_cells.append(f'<div class="block">B{index + 1}<br>{value}</div>')
    if trace is not None:
        note_count = int((trace["states"][step] != 0).sum())
    output = f"{note_count} sounding keys" if note_count is not None else "OFF · ONSET · HOLD"
    return (f'<div class="rack"><div class="rack-title"><span>INSIDE YOUR TRANSFORMER</span><span>{html.escape(label)}</span></div>'
            '<div class="signal"><div class="signal-box"><strong>Encode</strong>'
            f'<small>Previous notes + current chord<br>{width} learned features + position</small></div>'
            '<div class="signal-wire"></div><div class="signal-box"><strong>Attend & transform</strong>'
            f'<div class="blocks">{"".join(block_cells)}</div>'
            f'<small>{"RMS hidden activations" if trace is not None else "Causal self-attention + feed-forward"}</small></div>'
            '<div class="signal-wire"></div><div class="signal-box"><strong>Predict & sample</strong>'
            f'<small>2 roles × 88 keys × 3 states<br>{output}</small></div></div></div>')


def apply_preset():
    progression, tempo = PRESETS[st.session_state["preset"]]
    st.session_state["progression"] = progression
    st.session_state["tempo"] = tempo


def make_seed(table, tempo):
    notes = []
    for row in table.to_dict("records"):
        if any(pd.isna(row.get(key)) for key in ("Note", "Beat", "Length")):
            continue
        beat, length = float(row["Beat"]), float(row["Length"])
        if beat < 1 or length <= 0 or beat - 1 + length > 4.001:
            raise ValueError("Each seed note must fit in the first four-beat bar.")
        if not np.isclose((beat - 1) * 4, round((beat - 1) * 4)) or not np.isclose(length * 4, round(length * 4)):
            raise ValueError("Use quarter-beat steps for seed timing.")
        start, end = (beat - 1) * 60 / tempo, (beat - 1 + length) * 60 / tempo
        notes.append(engine.pretty_midi.Note(92, engine.pretty_midi.note_name_to_number(row["Note"]), start, end))
    grid = np.arange(17) * 60 / tempo / 4
    seed = engine.quantize_notes([notes, []], grid)[:, 0]
    if np.max((seed != 0).sum(-1)) > 2:
        raise ValueError("Use at most two simultaneous notes in your seed melody.")
    return seed


def render_bytes(states, tempo):
    with tempfile.TemporaryDirectory(prefix="pianogen_ui_") as folder:
        midi_path = Path(folder) / "pianogen.mid"
        engine.make_midi(states, tempo).write(str(midi_path))
        audio_path, backend = engine.render_audio(midi_path)
        return midi_path.read_bytes(), audio_path.read_bytes(), backend


def attention_chart(trace, layer, head, step):
    matrix = trace["attention"][layer].mean(0) if head == "Average" else trace["attention"][layer, int(head) - 1]
    size = step + 1
    query, key = np.indices((size, size))
    frame = pd.DataFrame({"query": query.ravel() + 1, "key": key.ravel() + 1,
                          "weight": matrix[:size, :size].ravel(), "masked": (key > query).ravel()})
    chart = alt.Chart(frame).mark_rect().encode(
        x=alt.X("key:O", title="Context frame attended to (key)", axis=alt.Axis(values=list(range(1, size + 1, 16)), labelAngle=0)),
        y=alt.Y("query:O", title="Frame being decoded (query)", sort="ascending",
                axis=alt.Axis(values=list(range(1, size + 1, 16)))),
        color=alt.condition(alt.datum.masked, alt.value("#0b131e"),
                            alt.Color("weight:Q", scale=alt.Scale(type="log", domain=[.0001, 1], clamp=True,
                                                                 range=["#132333", "#1b655e", "#86ead2"]),
                                      legend=alt.Legend(title="Weight · log", format=".0e"))),
        tooltip=[alt.Tooltip("query:Q", title="Query frame"), alt.Tooltip("key:Q", title="Key frame"),
                 alt.Tooltip("weight:Q", title="Attention weight", format=".4f"),
                 alt.Tooltip("masked:N", title="Future blocked")])
    return chart_style(chart.properties(width=600, height=330, description=
        f"Causal attention through frame {size}, block {layer + 1}, head {head}. Future positions are blocked."))


def activation_chart(trace, step):
    rows = [("Notes", trace["note_embeddings"][step]), ("Chord", trace["chord_embeddings"][step]),
            ("Position", trace["position_embeddings"][step]), ("Encoded input", trace["encoded"][step])]
    rows += [(f"Block {i + 1}", values[step]) for i, values in enumerate(trace["layers"])]
    rows += [("Final normalization", trace["final_hidden"][step])]
    values = pd.DataFrame([{"stage": name, "channel": index + 1, "activation": float(value)}
                           for name, vector in rows for index, value in enumerate(vector)])
    chart = alt.Chart(values).mark_rect().encode(
        x=alt.X("channel:O", title="Learned feature channel", axis=alt.Axis(values=list(range(1, len(rows[0][1]) + 1, 24)), labelAngle=0)),
        y=alt.Y("stage:N", sort=[name for name, _ in rows], title=None),
        color=alt.Color("activation:Q", scale=alt.Scale(domainMid=0, range=["#d3a168", "#132335", "#70d4c5"]),
                        legend=alt.Legend(title="Activation")),
        tooltip=[alt.Tooltip("stage:N"), alt.Tooltip("channel:Q"), alt.Tooltip("activation:Q", format=".4f")])
    return chart_style(chart.properties(width=850, height=290, description=
        f"Hidden activations at frame {step + 1}, from input projections through the decoder blocks."))


st.markdown('<div class="hero"><div class="hero-logo">♬</div><div class="hero-title">PianoGen<span>The glass-box composer</span></div></div>', unsafe_allow_html=True)
st.markdown('<p class="subtle">Write a starting phrase, choose your harmony, and watch a trained transformer compose.</p>', unsafe_allow_html=True)

default_checkpoint = "runs/pianogen/best.pt" if Path("runs/pianogen/best.pt").is_file() else "runs/smoke/best.pt"
with st.expander("Model settings", expanded=False):
    checkpoint_path = st.text_input("Local checkpoint", os.environ.get("PIANOGEN_CHECKPOINT", default_checkpoint), key="checkpoint")
if not Path(checkpoint_path).is_file():
    st.info("Choose your local trained checkpoint to start.")
    st.stop()
try:
    model, model_info = get_model(checkpoint_path, Path(checkpoint_path).stat().st_mtime_ns)
except (OSError, RuntimeError, ValueError, KeyError) as error:
    st.error(f"Could not load this model: {error}")
    st.stop()
parameters = sum(p.numel() for p in model.parameters())
checkpoint_version = (str(Path(checkpoint_path).resolve()), Path(checkpoint_path).stat().st_mtime_ns)
if st.session_state.get("checkpoint_version") != checkpoint_version:
    st.session_state.pop("take", None)
    st.session_state["checkpoint_version"] = checkpoint_version
st.markdown(f'<span class="pill accent">LOCAL CPU</span><span class="pill">{parameters / 1e6:.2f}M parameters</span>'
            f'<span class="pill">{len(model.layers)} decoder blocks · {model.settings["n_heads"]} attention heads</span>'
            f'<span class="pill">Checkpoint epoch {model_info.get("epoch", "—")}</span>', unsafe_allow_html=True)
if model_info["purpose"] == "smoke_test":
    st.warning("This is a CPU test checkpoint. Select runs/pianogen/best.pt for the trained model.")
st.write("")

st.session_state.setdefault("progression", "C G Am F")
st.session_state.setdefault("tempo", 100)
left, right = st.columns([.35, .65], gap="large")
seed_states, seed_error = None, None

with left:
    with st.container(border=True):
        st.markdown('<p class="eyebrow">01 · COMPOSE</p>', unsafe_allow_html=True)
        st.subheader("Make it your own")
        st.selectbox("Start with a progression", list(PRESETS), key="preset", on_change=apply_preset)
        progression = st.text_input("Chord progression", key="progression", help="One chord per bar. The progression repeats across eight bars.")
        tempo = st.slider("Tempo · BPM", 40, 200, key="tempo")
        with st.expander("Write a starting melody", expanded=False):
            use_seed = st.toggle("Use my first bar", key="use_seed")
            st.caption("Choose notes and their timing. The model adds accompaniment and continues for seven more bars.")
            pitch_options = [note_name(p) for p in range(48, 85)]
            seed_table = st.data_editor(
                pd.DataFrame({"Note": ["C5", "E5", "G5", "E5"], "Beat": [1.0, 2.0, 3.0, 4.0], "Length": [.5, .5, 1.0, .5]}),
                column_config={"Note": st.column_config.SelectboxColumn(options=pitch_options, required=True),
                               "Beat": st.column_config.NumberColumn(min_value=1.0, max_value=4.75, step=.25, format="%.2f"),
                               "Length": st.column_config.NumberColumn("Length · beats", min_value=.25, max_value=4.0, step=.25, format="%.2f")},
                hide_index=True, num_rows="dynamic", width="stretch", key="seed_editor")
            if use_seed:
                try:
                    seed_states = make_seed(seed_table, tempo)
                    st.caption(f"{int((seed_states == 1).sum())} seed notes · first bar fixed, including rests")
                except ValueError as error:
                    seed_error = str(error)
                    st.error(seed_error)
            if st.button("Preview my bar", disabled=not use_seed or seed_error is not None, width="stretch"):
                preview = np.stack([seed_states, np.zeros_like(seed_states)], axis=1)
                _, preview_audio, _ = render_bytes(preview, tempo)
                st.audio(preview_audio, format="audio/wav")
        a, b = st.columns(2)
        temperature = a.slider("Variation", .5, 1.4, .9, .05, help="Higher values broaden the sampling distribution.")
        take_seed = b.number_input("Take seed", 0, 2**31 - 1, 42, help="Reuse this seed to reproduce a take.")
        compose = st.button("Compose 8 bars", type="primary", width="stretch", disabled=seed_error is not None)
        st.caption("128 note frames · melody + accompaniment")
    with st.expander("What can I see inside?"):
        st.write("The current chord and previous note frame become learned vectors. Four causal transformer blocks mix that history. An output head predicts OFF, ONSET and HOLD for each piano key.")
        st.caption("Recorded probabilities come from generation. Attention and activations are exposed in an additional causal pass through the same trained layers.")

with right:
    with st.container(border=True):
        st.markdown('<p class="eyebrow">02 · THE COMPOSITION</p>', unsafe_allow_html=True)
        st.subheader("From harmony to piano")
        chord_slot = st.empty()
        machine_slot = st.empty()
        progress_slot = st.empty()
        roll_slot = st.empty()
        playback_slot = st.container()

if compose:
    try:
        engine.chord_progression(progression)
        labels = chord_labels(progression)
        started = time.perf_counter()
        def update_progress(step, states, probabilities):
            chord_slot.markdown(chords_html(labels, (step - 1) // 16), unsafe_allow_html=True)
            machine_slot.markdown(machine_html(model, step=step - 1, label=f"DECODING {step} / 128",
                                               note_count=int((states[-1] != 0).sum())), unsafe_allow_html=True)
            progress_slot.progress(step / engine.STEPS, text=f"Bar {(step - 1) // 16 + 1} of 8 · predicting piano frame {step}")
            roll_slot.altair_chart(piano_roll(states, len(seed_states) if seed_states is not None else 0, height=245),
                                  width="stretch", theme=None)
        states, conditions, trace = engine.generate_with_trace(
            model, progression, seed=int(take_seed), temperature=temperature,
            melody_seed=seed_states, on_step=update_progress)
        progress_slot.progress(1.0, text="Rendering piano audio…")
        midi_bytes, audio_bytes, backend = render_bytes(states, tempo)
        metadata = {"chords": progression, "tempo_bpm": tempo, "seed": int(take_seed), "temperature": temperature,
                    "bars": 8, "seed_frames": trace["prefix_frames"], "checkpoint": checkpoint_path,
                    "checkpoint_epoch": model_info.get("epoch"), "training_updates": model_info["global_step"],
                    "seconds_to_generate": round(time.perf_counter() - started, 2),
                    "audio_backend": backend, "metrics": engine.music_metrics(states, conditions),
                    "readout_max_probability_error": trace["readout_max_error"]}
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **{name: value for name, value in trace.items() if isinstance(value, np.ndarray)})
        st.session_state["take"] = dict(trace=trace, metadata=metadata, midi=midi_bytes, audio=audio_bytes,
                                        trace_bytes=buffer.getvalue())
        st.session_state["frame"] = 128
        progress_slot.empty()
    except (ValueError, RuntimeError, OSError) as error:
        progress_slot.empty()
        with right:
            st.error(str(error))

take = st.session_state.get("take")
if not take:
    chord_slot.markdown(chords_html(chord_labels(progression)), unsafe_allow_html=True)
    machine_slot.markdown(machine_html(model), unsafe_allow_html=True)
    roll_slot.altair_chart(piano_roll(np.zeros((0, 2, 88), dtype=np.uint8), height=280), width="stretch", theme=None)
    with playback_slot:
        st.markdown('<div class="empty">Your composition will appear here.<br><small>Choose chords or write a starting melody, then compose.</small></div>', unsafe_allow_html=True)
else:
    trace, metadata = take["trace"], take["metadata"]
    with right:
        frame = st.slider("Look inside a note step", 1, 128, key="frame",
                          help="Scrub the recorded generation. This does not regenerate or seek the audio player.") - 1
    chord_slot.markdown(chords_html(chord_labels(metadata["chords"]), frame // 16), unsafe_allow_html=True)
    machine_slot.markdown(machine_html(model, trace, frame, label=f"FRAME {frame + 1} / 128"), unsafe_allow_html=True)
    roll_slot.altair_chart(piano_roll(trace["states"], trace["prefix_frames"], frame, height=260), width="stretch", theme=None)
    with playback_slot:
        st.audio(take["audio"], format="audio/wav")
        st.caption(f'{metadata["chords"]} · {metadata["tempo_bpm"]} BPM · {metadata["audio_backend"]} · generated in {metadata["seconds_to_generate"]:.1f}s')
        one, two, three = st.columns(3)
        one.download_button("Download MIDI", take["midi"], "pianogen.mid", "audio/midi", width="stretch")
        two.download_button("Download audio", take["audio"], "pianogen.wav", "audio/wav", width="stretch")
        three.download_button("Download trace", take["trace_bytes"], "pianogen_trace.npz", "application/octet-stream", width="stretch")

st.write("")
st.markdown('<p class="eyebrow">03 · OPEN THE GLASS COVER</p>', unsafe_allow_html=True)
st.subheader("Inspect a decision")
st.caption("Follow a single note frame from chord features to the probabilities used to choose its notes.")

if not take:
    with st.container(border=True):
        st.markdown('<div class="empty">The inspection views use real model data.<br>Compose a piece to reveal its attention, activations and decisions.</div>', unsafe_allow_html=True)
else:
    trace, metadata = take["trace"], take["metadata"]
    current = trace["states"][frame]
    current_notes = [note_name(p + engine.LOWEST_NOTE) for p in np.flatnonzero(current[0])]
    first, second, third, fourth = st.columns(4)
    first.metric("Position", f"Bar {frame // 16 + 1} · beat {(frame % 16) / 4 + 1:g}")
    second.metric("Melody sounding", " · ".join(current_notes) if current_notes else "Rest")
    third.metric("Accompaniment", f"{int((current[1] != 0).sum())} keys")
    fourth.metric("Melody source", "Your seed" if frame < trace["prefix_frames"] else "Model")
    encoding_tab, attention_tab, probability_tab, activation_tab = st.tabs(
        ["Input encoding", "Attention", "Note probabilities", "Hidden activations"])
    with encoding_tab:
        left_input, right_input = st.columns([.42, .58], gap="large")
        with left_input:
            label = chord_labels(metadata["chords"])[frame // 16]
            vector = trace["chords"][frame]
            tones = [NOTE_NAMES[p] for p in np.flatnonzero(vector[:12])]
            root = NOTE_NAMES[int(np.argmax(vector[12:25]))] if vector[24] == 0 else "No chord"
            bass = NOTE_NAMES[int(np.argmax(vector[25:38]))] if vector[37] == 0 else "No chord"
            st.markdown(f"**Current chord: {label}**")
            st.write("Chord tones: " + ", ".join(tones))
            st.write(f"Root: {root} · Bass: {bass}")
            previous = trace["states"][frame - 1] if frame else np.zeros((2, 88), dtype=np.uint8)
            st.write("Previous melody: " + (", ".join(note_name(p + 21) for p in np.flatnonzero(previous[0])) or "silence"))
            st.write("Previous accompaniment: " + (", ".join(note_name(p + 21) for p in np.flatnonzero(previous[1])) or "silence"))
            st.caption("The previous note frame provides 352 onset/hold indicators. The chord provides 38 features. Separate learned projections map them to the same hidden width.")
        with right_input:
            data = []
            for group, offset, count in (("Chord tones", 0, 12), ("Root", 12, 13), ("Bass", 25, 13)):
                for index in range(count):
                    data.append(dict(group=group, pitch=(NOTE_NAMES + ["N"])[index], value=int(vector[offset + index])))
            chart = alt.Chart(pd.DataFrame(data)).mark_rect(cornerRadius=3).encode(
                x=alt.X("pitch:N", sort=NOTE_NAMES + ["N"], title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("group:N", sort=["Chord tones", "Root", "Bass"], title=None),
                color=alt.Color("value:Q", scale=alt.Scale(domain=[0, 1], range=["#152337", TEAL]), legend=None),
                tooltip=["group:N", "pitch:N", "value:Q"])
            st.altair_chart(chart_style(chart.properties(height=170)), width="stretch", theme=None)
    with attention_tab:
        controls, plot = st.columns([.24, .76], gap="large")
        with controls:
            layer = st.selectbox("Decoder block", range(1, len(model.layers) + 1), index=len(model.layers) - 1) - 1
            head = st.selectbox("Attention head", ["Average"] + [str(i) for i in range(1, model.settings["n_heads"] + 1)])
            st.write("Brighter cells receive more attention weight.")
            st.caption("A logarithmic color scale makes small weights visible. Hover for exact values.")
            st.caption("The dark upper triangle is masked: a frame cannot attend to its future. The view stops at your selected frame.")
            st.caption("Attention is not a complete causal explanation of a note choice.")
        with plot:
            st.altair_chart(attention_chart(trace, layer, head, frame), width="stretch", theme=None)
    with probability_tab:
        role_name = st.radio("Piano role", ["Melody", "Accompaniment"], horizontal=True)
        role = 0 if role_name == "Melody" else 1
        probabilities = trace["probabilities"][frame, role]
        active = np.flatnonzero(trace["states"][frame, role] != 0)
        candidates = list(dict.fromkeys(list(active) + list(np.argsort(probabilities[:, 1])[-8:][::-1])))[:10]
        values = [dict(note=note_name(p + 21), state=state, probability=float(probabilities[p, index]))
                  for p in candidates for index, state in enumerate(["OFF", "ONSET", "HOLD"])]
        chart = alt.Chart(pd.DataFrame(values)).mark_bar(cornerRadius=2).encode(
            x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Sampling probability"),
            y=alt.Y("note:N", sort=[note_name(p + 21) for p in candidates], title=None),
            color=alt.Color("state:N", scale=alt.Scale(domain=["OFF", "ONSET", "HOLD"], range=["#34465c", GOLD, TEAL]),
                            legend=alt.Legend(title=None, orient="top")),
            order=alt.Order("state:N"),
            tooltip=["note:N", "state:N", alt.Tooltip("probability:Q", format=".1%")])
        st.altair_chart(chart_style(chart.properties(height=280)), width="stretch", theme=None)
        labels = ["OFF", "ONSET", "HOLD"]
        decisions = [dict(Note=note_name(p + 21), **{"P(ONSET)": f"{probabilities[p, 1]:.1%}",
                     "Sampled": labels[int(trace["sampled"][frame, role, p])],
                     "Final": labels[int(trace["states"][frame, role, p])],
                     "Source": "Your seed" if role == 0 and frame < trace["prefix_frames"] else ("Voice limit" if trace["pruned"][frame, role, p] else "Model")})
                     for p in candidates]
        st.dataframe(pd.DataFrame(decisions), hide_index=True, width="stretch")
        st.caption("Each key has its own OFF/ONSET/HOLD distribution; probabilities sum to one per key, not across the keyboard. These are the actual probabilities after class-weight correction and temperature. Sampling, voice limits and your optional seed determine the final frame.")
    with activation_tab:
        st.altair_chart(activation_chart(trace, frame), width="stretch", theme=None)
        st.caption("Actual activation values in all learned feature channels. The row for each block is its output for the selected frame. Channels are learned features, not named notes or a complete explanation of musical meaning.")
    with st.expander("Take details and readout verification"):
        st.json(metadata)
        st.caption("The attention readout re-evaluates the generated sequence with per-head weights exposed. Its probabilities are checked against those recorded during decoding; small floating-point differences are expected.")
        st.download_button("Download take settings", json.dumps(metadata, indent=2), "pianogen_take.json", "application/json")

st.markdown('<div class="footer">PianoGen · trained on POP909 · inference stays on this computer · model code in PianoGen.ipynb</div>', unsafe_allow_html=True)
