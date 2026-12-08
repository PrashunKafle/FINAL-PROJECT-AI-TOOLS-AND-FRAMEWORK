import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pretty_midi
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

# Hyperparameters. Eight bars have 128 sixteenth-note steps.
BARS, STEPS_PER_BAR, PITCHES, LOWEST_NOTE = 8, 16, 88, 21
STEPS = BARS * STEPS_PER_BAR
D_MODEL, HEADS, LAYERS = 192, 6, 4
EPOCHS, BATCH_SIZE, LEARNING_RATE, SEED = 40, 32, 0.0003, 42
CLASS_WEIGHTS = [1.0, 4.0, 1.0]
DATASET = "POP909-Dataset-master/POP909"
DATA = "data/processed"
ROOT = Path(__file__).resolve().parent
torch.set_num_threads(4)

QUALITIES = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10),
    "dim": (0, 3, 6), "aug": (0, 4, 8), "sus2": (0, 2, 7),
    "sus4": (0, 5, 7), "maj6": (0, 4, 7, 9), "min6": (0, 3, 7, 9),
    "hdim7": (0, 3, 6, 10), "dim7": (0, 3, 6, 9),
    "minmaj7": (0, 3, 7, 11), "sus4(b7)": (0, 5, 7, 10),
}
ALIASES = {"": "maj", "M": "maj", "m": "min", "M7": "maj7", "m7": "min7",
           "6": "maj6", "m6": "min6", "m7b5": "hdim7", "mMaj7": "minmaj7",
           "mM7": "minmaj7", "o": "dim", "o7": "dim7", "+": "aug",
           "sus": "sus4", "7sus4": "sus4(b7)", "major": "maj", "minor": "min"}


def note_number(name):
    match = re.fullmatch(r"([A-Ga-g])([#b]?)", name)
    if not match:
        raise ValueError(f"Invalid note name: {name}")
    return ({"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[match[1].upper()]
            + {"": 0, "#": 1, "b": -1}[match[2]]) % 12


def chord_vector(symbol):
    # 12 chord tones + 13 roots + 13 bass notes (including no-chord).
    vector = np.zeros(38, dtype=np.uint8)
    symbol = symbol.strip().replace("♯", "#").replace("♭", "b")
    if symbol.upper() in {"N", "NC", "N.C."}:
        vector[24] = vector[37] = 1
        return vector
    match = re.fullmatch(r"([A-Ga-g][#b]?)(?::)?([^/]*)(?:/(.+))?", symbol)
    if not match or ALIASES.get(match[2], match[2]) not in QUALITIES:
        raise ValueError(f"Unsupported chord: {symbol}. Try C, G7, Am, Fmaj7 or D/F#.")
    root = note_number(match[1])
    quality = ALIASES.get(match[2], match[2])
    bass = root
    if match[3]:
        degree = re.fullmatch(r"([b#]?)([1-7])", match[3])
        if degree:
            bass = (root + (0, 2, 4, 5, 7, 9, 11)[int(degree[2]) - 1]
                    + {"": 0, "b": -1, "#": 1}[degree[1]]) % 12
        else:
            bass = note_number(match[3])
    for interval in QUALITIES[quality]:
        vector[(root + interval) % 12] = 1
    vector[bass] = vector[12 + root] = vector[25 + bass] = 1
    return vector


def chord_progression(text):
    symbols = [s for s in re.split(r"[\s,;|\-–—−]+", text.strip()) if s]
    if not symbols:
        raise ValueError("Enter a chord progression, for example C G Am F.")
    chords = np.stack([chord_vector(symbols[bar % len(symbols)]) for bar in range(BARS)])
    return np.repeat(chords, STEPS_PER_BAR, axis=0)


def quantize_notes(notes, grid):
    active = np.zeros((len(grid) - 1, 2, PITCHES), dtype=bool)
    onsets = np.zeros_like(active)
    for role, track in enumerate(notes):
        for note in track:
            if not LOWEST_NOTE <= note.pitch < LOWEST_NOTE + PITCHES:
                continue
            if note.end <= grid[0] or note.start >= grid[-1]:
                continue
            start, end = np.rint(np.interp([note.start, note.end], grid, np.arange(len(grid)))).astype(int)
            start = min(start, len(active) - 1)
            end = min(max(start + 1, end), len(active))
            pitch = note.pitch - LOWEST_NOTE
            active[start:end, role, pitch] = True
            onsets[start, role, pitch] = True
    # 0 = off, 1 = new note, 2 = hold a note from the previous step.
    return np.where(onsets, 1, np.where(active, 2, 0)).astype(np.uint8)


def preprocess(dataset=DATASET, output=DATA, limit=None):
    dataset, output = Path(dataset), Path(output)
    if (output / "train.npz").exists():
        raise FileExistsError(f"{output} is already preprocessed. Use it for training or choose another --data folder.")
    songs = sorted(p for p in dataset.iterdir() if p.is_dir() and p.name.isdigit()
                   and (p / f"{p.name}.mid").exists())[:limit]
    if len(songs) < 3:
        raise ValueError("Need at least three POP909 songs for train/validation/test splits.")
    ids = np.random.default_rng(SEED).permutation([p.name for p in songs]).tolist()
    n = max(1, len(ids) // 10)
    splits = {"train": sorted(ids[2 * n:]), "val": sorted(ids[:n]), "test": sorted(ids[n:2 * n])}
    split_of = {song: split for split, names in splits.items() for song in names}
    buffers = {split: {key: [] for key in ("states", "chords", "song_ids", "start_seconds")} for split in splits}
    print(f"Found {len(songs)} canonical songs. Reading MELODY/BRIDGE, PIANO, beats and MIDI chords.", flush=True)
    for number, song in enumerate(songs, 1):
        try:
            midi = pretty_midi.PrettyMIDI(str(song / f"{song.name}.mid"))
            notes = [[], []]
            for instrument in midi.instruments:
                if not instrument.is_drum and instrument.name.upper() in {"MELODY", "BRIDGE", "PIANO"}:
                    role = 1 if instrument.name.upper() == "PIANO" else 0
                    notes[role].extend(instrument.notes)
            beats = np.loadtxt(song / "beat_midi.txt", ndmin=2)
            if beats.shape[1] != 3 or np.any(np.diff(beats[:, 0]) <= 0):
                raise ValueError("Invalid beat annotations")
            records = [line.split() for line in (song / "chord_midi.txt").read_text().splitlines() if line.strip()]
            starts = np.array([float(row[0]) for row in records])
            ends = np.array([float(row[1]) for row in records])
            vectors = [chord_vector(row[2]) for row in records]
            downbeats = np.flatnonzero(beats[:, 2] > 0.5)
            previous_bar = -4
            for bar in range(len(downbeats) - BARS):
                selected = downbeats[bar:bar + BARS + 1]
                if bar - previous_bar < 4 or not np.all(np.diff(selected) == 4):
                    continue
                previous_bar = bar
                times = beats[selected[0]:selected[-1] + 1, 0]
                grid = np.interp(np.arange(STEPS + 1) / 4, np.arange(len(times)), times)
                states = quantize_notes(notes, grid)
                if any(np.count_nonzero(states[:, role] == 1) < 4 for role in range(2)):
                    continue
                chords = np.repeat(chord_vector("N")[None], STEPS, axis=0)
                for step, time in enumerate(grid[:-1] + 0.00001):
                    index = np.searchsorted(starts, time, side="right") - 1
                    if index >= 0 and time < ends[index]:
                        chords[step] = vectors[index]
                buffer = buffers[split_of[song.name]]
                for key, value in (("states", states), ("chords", chords),
                                   ("song_ids", song.name), ("start_seconds", grid[0])):
                    buffer[key].append(value)
        except (OSError, ValueError, IndexError, EOFError) as error:
            print(f"Skipping {song.name}: {error}")
        if number % 50 == 0:
            print(f"Read {number}/{len(songs)} songs", flush=True)
    if any(not buffer["states"] for buffer in buffers.values()):
        raise ValueError("A split has no usable eight-bar windows. Try more songs.")
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, buffer in buffers.items():
        np.savez_compressed(output / f"{split}.npz", states=np.stack(buffer["states"]),
                            chords=np.stack(buffer["chords"]), song_ids=np.array(buffer["song_ids"], dtype="U3"),
                            start_seconds=np.array(buffer["start_seconds"]))
        counts[split] = len(buffer["states"])
    (output / "manifest.json").write_text(json.dumps({"song_splits": splits, "windows": counts,
                                                     "steps": STEPS, "seed": SEED}, indent=2))
    print(f"Saved to {output}: {counts}")


class PianoTransformer(nn.Module):
    def __init__(self, d_model=D_MODEL, n_heads=HEADS, n_layers=LAYERS,
                 ff_multiplier=4, dropout=0.1, max_steps=STEPS):
        super().__init__()
        self.settings = dict(d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                             ff_multiplier=ff_multiplier, dropout=dropout, max_steps=max_steps)
        self.class_weights = CLASS_WEIGHTS
        self.note_projection = nn.Linear(2 * PITCHES * 2, d_model)
        self.chord_projection = nn.Linear(38, d_model)
        self.position = nn.Embedding(max_steps, d_model)
        self.bar_position = nn.Embedding(STEPS_PER_BAR, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(
            d_model, n_heads, d_model * ff_multiplier, dropout, activation="gelu",
            batch_first=True, norm_first=True) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, 2 * PITCHES * 3)
        self.register_buffer("causal_mask", torch.triu(torch.ones(max_steps, max_steps, dtype=torch.bool), 1), persistent=False)

    def forward(self, previous, chords):
        batch, length = previous.shape[:2]
        features = torch.cat([(previous == 1).float().flatten(2), (previous == 2).float().flatten(2)], dim=-1)
        positions = torch.arange(length, device=previous.device)
        hidden = self.note_projection(features) + self.chord_projection(chords.float())
        hidden = hidden + self.position(positions) + self.bar_position(positions % STEPS_PER_BAR)
        hidden = self.dropout(self.input_norm(hidden))
        # The causal mask prevents attention to future notes and chords.
        for layer in self.layers:
            hidden = layer(hidden, src_mask=self.causal_mask[:length, :length])
        logits = self.output(self.final_norm(hidden)).view(batch, length, 2, PITCHES, 3)
        invalid_hold = (previous == 0).unsqueeze(-1) & (torch.arange(3, device=previous.device) == 2)
        return logits.masked_fill(invalid_hold, -10000)


def previous_frames(states):
    return torch.cat([torch.zeros_like(states[:, :1]), states[:, :-1]], dim=1)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("global_step", 0) < 1:
        raise ValueError("Choose a checkpoint that has actually been trained.")
    model = PianoTransformer(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    # Also accepts the checkpoints made by the previous project version.
    model.class_weights = checkpoint.get("class_weights", checkpoint.get("train_config", {}).get("class_weights", CLASS_WEIGHTS))
    model.eval()
    return model, checkpoint


@torch.no_grad()
def validation(model, loader, device):
    model.eval()
    total_loss, tokens, tp, fp, fn = 0, 0, 0, 0, 0
    weights = torch.tensor(model.class_weights, device=device)
    for states, chords in loader:
        states, chords = states.to(device).long(), chords.to(device)
        logits = model(previous_frames(states), chords) - weights.log()
        total_loss += F.cross_entropy(logits.reshape(-1, 3), states.reshape(-1), reduction="sum").item()
        tokens += states.numel()
        predicted, actual = logits.argmax(-1) == 1, states == 1
        tp += int((predicted & actual).sum())
        fp += int((predicted & ~actual).sum())
        fn += int((~predicted & actual).sum())
    return total_loss / tokens, 2 * tp / max(1, 2 * tp + fp + fn)


def train(data=DATA, run_dir="runs/pianogen", epochs=EPOCHS, device="auto", smoke=False, resume=None):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu locally, or run on the SLURM GPU node.")
    run_dir = Path(run_dir)
    if (run_dir / "last.pt").exists() and not resume:
        raise FileExistsError(f"{run_dir} already has checkpoints. Use --resume or a different --run-dir.")
    if epochs < 1:
        raise ValueError("Use at least one training epoch.")
    start_epoch, step, best_loss = 0, 0, float("inf")
    if resume:
        model, checkpoint = load_model(resume, device)
        start_epoch, step = checkpoint["epoch"], checkpoint["global_step"]
        best_loss = checkpoint["best_val_nll"]
        smoke = checkpoint["purpose"] == "smoke_test"
    else:
        model = PianoTransformer(d_model=64, n_heads=4, n_layers=2, ff_multiplier=3, dropout=0) if smoke else PianoTransformer()
    loaders = {}
    for split in ("train", "val"):
        with np.load(Path(data) / f"{split}.npz", allow_pickle=False) as saved:
            states, chords = saved["states"], saved["chords"]
        if smoke:
            states, chords = states[:40 if split == "train" else 4], chords[:40 if split == "train" else 4]
        dataset = TensorDataset(torch.from_numpy(states), torch.from_numpy(chords))
        loaders[split] = DataLoader(dataset, batch_size=4 if smoke else BATCH_SIZE, shuffle=split == "train")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    weights = torch.tensor(model.class_weights, device=device)
    if resume:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    else:
        # Most piano keys are off. Initialize the output bias from training-only counts.
        states = loaders["train"].dataset.tensors[0]
        counts = torch.stack([(states == value).sum((0, 1)) for value in range(3)], dim=-1).float().to(device) + 1
        with torch.no_grad():
            model.output.bias.copy_(((counts / counts.sum(-1, keepdim=True)).log() + weights.log()).flatten())
            nn.init.normal_(model.output.weight, std=0.01)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training on {device}: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    metrics = run_dir / "metrics.csv"
    append = resume and metrics.exists()
    with metrics.open("a" if append else "w", newline="") as handle:
        writer = csv.writer(handle)
        if not append:
            writer.writerow(["epoch", "train_loss", "val_loss", "onset_f1"])
        for epoch in range(start_epoch, epochs):
            model.train()
            total_loss = 0
            for states, chords in loaders["train"]:
                states, chords = states.to(device).long(), chords.to(device)
                logits = model(previous_frames(states), chords)
                loss = F.cross_entropy(logits.reshape(-1, 3), states.reshape(-1), weight=weights)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * len(states)
                step += 1
            val_loss, onset_f1 = validation(model, loaders["val"], device)
            train_loss = total_loss / len(loaders["train"].dataset)
            writer.writerow([epoch + 1, train_loss, val_loss, onset_f1])
            handle.flush()
            print(f"Epoch {epoch + 1}/{epochs}: train={train_loss:.4f}, val={val_loss:.4f}, onset F1={onset_f1:.4f}", flush=True)
            improved = val_loss < best_loss
            best_loss = min(best_loss, val_loss)
            checkpoint = {"model_config": model.settings, "model_state": model.state_dict(),
                          "optimizer_state": optimizer.state_dict(), "class_weights": model.class_weights,
                          "epoch": epoch + 1, "global_step": step, "best_val_nll": best_loss,
                          "purpose": "smoke_test" if smoke else "training"}
            torch.save(checkpoint, run_dir / "last.pt")
            if improved:
                torch.save(checkpoint, run_dir / "best.pt")
    print(f"Checkpoints and losses: {run_dir}")


@torch.no_grad()
def generate(model, text, seed=SEED, temperature=0.9):
    model.eval()
    device = next(model.parameters()).device
    features = chord_progression(text)
    chords = torch.from_numpy(features)[None].to(device)
    previous = torch.zeros(1, STEPS, 2, PITCHES, dtype=torch.long, device=device)
    states = torch.zeros(STEPS, 2, PITCHES, dtype=torch.long)
    random = torch.Generator()
    random.seed() if seed is None else random.manual_seed(seed)
    weights = torch.tensor(model.class_weights, device=device)
    for step in range(STEPS):
        # Sample only from probabilities predicted by the trained transformer.
        logits = model(previous[:, :step + 1], chords[:, :step + 1])[0, -1] - weights.log()
        logits = (logits / temperature).float().cpu()
        frame = torch.multinomial(logits.softmax(-1).reshape(-1, 3), 1, generator=random).reshape(2, PITCHES)
        for role, cap in enumerate((2, 8)):
            active = torch.nonzero(frame[role] != 0).flatten()
            if len(active) > cap:
                scores = torch.logsumexp(logits[role, active, 1:], -1) - logits[role, active, 0]
                frame[role, active[torch.argsort(scores)[:len(active) - cap]]] = 0
        states[step] = frame
        if step + 1 < STEPS:
            previous[0, step + 1] = frame.to(device)
    return states.numpy().astype(np.uint8), features


def make_midi(states, tempo=100):
    if not 20 <= tempo <= 300:
        raise ValueError("Use a tempo between 20 and 300 BPM.")
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo, resolution=480)
    midi.time_signature_changes.append(pretty_midi.TimeSignature(4, 4, 0))
    seconds_per_step = 60 / tempo / 4
    for role, name in enumerate(("MELODY", "ACCOMPANIMENT")):
        piano = pretty_midi.Instrument(0, name=name)
        for pitch in range(PITCHES):
            start = None
            for step in range(len(states) + 1):
                state = states[step, role, pitch] if step < len(states) else 0
                if start is not None and state in (0, 1):
                    piano.notes.append(pretty_midi.Note(92 if role == 0 else 72, pitch + LOWEST_NOTE,
                                                       start * seconds_per_step, step * seconds_per_step))
                    start = None
                if state and start is None:
                    start = step
        midi.instruments.append(piano)
    midi.text_events.append(pretty_midi.Text("PianoGen end", len(states) * seconds_per_step))
    return midi


def render_audio(midi_path, wav_path=None, preview=False):
    midi_path = Path(midi_path)
    wav_path = Path(wav_path) if wav_path else midi_path.with_suffix(".wav")
    fluid = os.environ.get("PIANOGEN_FLUIDSYNTH") or shutil.which("fluidsynth")
    fluid = fluid or next((str(p) for p in (ROOT / "tools").rglob("fluidsynth.exe")), None)
    font = Path(os.environ.get("PIANOGEN_SOUNDFONT", str(ROOT / "soundfonts/TimGM6mb.sf2")))
    if fluid and font.is_file() and not preview:
        command = [fluid, "-ni", "-F", str(wav_path), "-T", "wav", "-r", "22050", "-g", "0.6", str(font), str(midi_path)]
        try:
            result = subprocess.run(command, capture_output=True, timeout=60,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if result.returncode == 0 and wav_path.is_file():
                return wav_path, "FluidSynth piano"
        except (OSError, subprocess.TimeoutExpired):
            print("FluidSynth unavailable; using a synthesized preview.")
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    audio = midi.synthesize(fs=22050, normalize=False) if any(i.notes for i in midi.instruments) else np.zeros(int(midi.get_end_time() * 22050))
    if len(audio) and np.abs(audio).max() > 0:
        audio = 0.9 * audio / np.abs(audio).max()
    with wave.open(str(wav_path), "wb") as output:
        output.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
        output.writeframes((audio * 32767).astype("<i2").tobytes())
    return wav_path, "Synthesized preview"


def music_metrics(states, chords):
    active, onsets = states != 0, states == 1
    tones = chords[:, (np.arange(PITCHES) + LOWEST_NOTE) % 12][:, None, :] > 0
    scored = active & (chords[:, :12].sum(-1) > 0)[:, None, None]
    counts = onsets.sum((0, 1))
    probabilities = counts[counts > 0] / max(1, counts.sum())
    return {"chord_tone_fraction": float((scored & tones).sum() / scored.sum()) if scored.any() else None,
            "melody_notes": int(onsets[:, 0].sum()), "accompaniment_notes": int(onsets[:, 1].sum()),
            "unique_pitches": int((counts > 0).sum()),
            "pitch_entropy_bits": float(-(probabilities * np.log2(probabilities)).sum()),
            "silent_frame_fraction": float((~active.any((1, 2))).mean()),
            "polyphonic_frame_fraction": float((active.sum((1, 2)) > 1).mean())}


def evaluate(checkpoint, data=DATA, output="reports/evaluation.json", text="C G Am F"):
    model, info = load_model(checkpoint)
    with np.load(Path(data) / "test.npz", allow_pickle=False) as saved:
        dataset = TensorDataset(torch.from_numpy(saved["states"]), torch.from_numpy(saved["chords"]))
    loss, f1 = validation(model, DataLoader(dataset, batch_size=BATCH_SIZE), "cpu")
    samples, scores = [], []
    for seed in range(3):
        states, chords = generate(model, text, seed=seed)
        samples.append(states == 1)
        scores.append(music_metrics(states, chords))
    distances = []
    for i in range(3):
        for j in range(i):
            union = (samples[i] | samples[j]).sum()
            if union:
                distances.append(float((samples[i] ^ samples[j]).sum() / union))
    report = {"test_loss": loss, "onset_f1": f1, "purpose": info["purpose"], "progression": text,
              "samples": scores, "onset_diversity": float(np.mean(distances)) if distances else None}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PianoGen: preprocess, train, generate, or evaluate")
    parser.add_argument("command", choices=["preprocess", "train", "generate", "evaluate"])
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--checkpoint", default="runs/pianogen/best.pt")
    parser.add_argument("--chords", default="C G Am F")
    parser.add_argument("--tempo", type=int, default=100)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--run-dir")
    parser.add_argument("--resume")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.command == "preprocess":
        preprocess(args.dataset, args.data, args.limit)
    elif args.command == "train":
        train(args.data, args.run_dir or ("runs/smoke" if args.smoke else "runs/pianogen"),
              args.epochs if args.epochs is not None else (2 if args.smoke else EPOCHS),
              "cpu" if args.smoke and args.device == "auto" else args.device, args.smoke, args.resume)
    elif args.command == "generate":
        model, info = load_model(args.checkpoint)
        states, chords = generate(model, args.chords, seed=args.seed)
        output = Path(args.output or "outputs/piano.mid")
        output.parent.mkdir(parents=True, exist_ok=True)
        make_midi(states, args.tempo).write(str(output))
        audio, backend = render_audio(output)
        print(f"Saved {output} and {audio} ({backend}); model: {info['purpose']}")
        print(json.dumps(music_metrics(states, chords), indent=2))
    else:
        evaluate(args.checkpoint, args.data, args.output or "reports/evaluation.json", args.chords)
