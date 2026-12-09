import argparse
import json
from pathlib import Path

# Share the notebook's definitions with the Streamlit app and SLURM commands.
_notebook_path = Path(__file__).with_name("PianoGen.ipynb")
_notebook = json.loads(_notebook_path.read_text(encoding="utf-8"))
for _index, _cell in enumerate(_notebook["cells"]):
    if _cell["cell_type"] == "code" and "definitions" in _cell.get("metadata", {}).get("tags", []):
        exec(compile("".join(_cell["source"]), f"PianoGen.ipynb cell {_index}", "exec"), globals())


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
