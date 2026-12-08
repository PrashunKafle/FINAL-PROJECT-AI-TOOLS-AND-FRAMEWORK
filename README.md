# FINAL PROJECT AI TOOLS AND FRAMEWORK

PianoGen is a chord-conditioned PyTorch transformer that generates eight bars of piano melody and accompaniment. It was trained on POP909.

## Generate and listen locally

From the repository root, use Python 3.11 or newer.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app loads the included inference checkpoint and provides WAV and MIDI downloads. For command-line generation, run:

```bash
python main.py generate --chords "C G Am F" --tempo 100
```

Open `outputs/piano.wav` in your local player. With FluidSynth on your PATH and a SoundFont at `soundfonts/TimGM6mb.sf2`, PianoGen renders sampled piano. It otherwise renders a synthesized preview. Set `PIANOGEN_SOUNDFONT` to use a different SoundFont.

`PianoGen.ipynb` documents the full pipeline. Its data inspection, evaluation and training cells require POP909 and the corresponding preprocessed data. The app and CLI generate directly from the included weights.

## Train on Slurm

Place the POP909 dataset under `POP909-Dataset-master/POP909/` on the cluster. Set up `.venv` with the project's dependencies and the cluster's CUDA-compatible PyTorch build. Then run:

```bash
python main.py preprocess
sbatch train.slurm
```

Pass your cluster's partition and account flags to `sbatch` if required. The job uses one GPU and resumes from `runs/pianogen/last.pt` when that training checkpoint exists. To use a newer model locally, transfer `runs/pianogen/best.pt` from Slurm and select it in the app. Keep `last.pt` on Slurm for resuming training.

Dataset credit goes to Wang et al., *POP909: A Pop-song Dataset for Piano Arrangement Generation*, ISMIR 2020.
