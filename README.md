# PianoGen

A semester project: train a small PyTorch transformer on POP909 and generate eight bars of piano from chords such as `C G Am F`. Training runs on the SLURM GPU cluster; generation and the interface run on this PC's CPU.

| File | What it does |
| --- | --- |
| `PianoGen.ipynb` | The complete implementation, divided into numbered sections like `gpt-in-class.ipynb` |
| `main.py` | Short launcher that reads the notebook's implementation cells for SLURM and Streamlit |
| `app.py` | Local composer, first-bar melody editor, piano roll and model inspection views |
| `train.slurm` | Requests one GPU and runs training; resumes from the last saved epoch |
| `requirements.txt` | Model/UI dependencies and the Jupyter Python kernel |
| `README.md` | These instructions |

The notebook has sections for libraries, parameters, data loading, tokenization, training batches, causal masking, transformer blocks, input embeddings, the decoder model, training, generation, audio, evaluation and model inspection. The class reference remains unchanged. `.streamlit/config.toml` sets the local address and interface theme.

Hyperparameters are in the notebook's **0. Parameters** section. The full model uses four transformer layers, 192 hidden units and six attention heads. Each of 128 time steps predicts OFF, ONSET or HOLD for 88 keys in two roles: melody (MELODY + BRIDGE) and accompaniment (PIANO). Chord tones, root and bass condition each step. This is a GPT-style decoder-only transformer; it has no VAE component or separate transformer encoder.

## Open the notebook first

Open `PianoGen.ipynb` in VS Code or Jupyter and select **PianoGen (.venv)** as its kernel. Run the cells from top to bottom. `RUN_TRAINING=False` initially, so Run All inspects the data, loads the trained inference checkpoint and generates an example without retraining.

For a short CPU training check, set `RUN_TRAINING=True` and `SMOKE_TEST=True`. For full training inside a GPU allocation, set `SMOKE_TEST=False` and `RUN_TRAINING=True`. The notebook saves checkpoints and displays MIDI/audio links plus evaluation results.

On a new machine, install the requirements and register the kernel:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name pianogen --display-name "PianoGen (.venv)"
```

## Run on this PC

Run commands from this project folder. The existing `.venv` is ready:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open **http://127.0.0.1:8501**. The app uses the trained model on your CPU.

1. Choose a common chord progression or type your own. Each chord lasts one bar; the progression repeats to fill eight bars.
2. Set the tempo. Optionally expand **Write a starting melody**, enable **Use my first bar**, and edit the note, starting beat and length of each note. Beats start at 1; use 0.25-beat increments. You can add/delete rows and preview the bar. At most two notes can overlap.
3. Click **Compose 8 bars**. The piano roll fills as the model generates melody and accompaniment. Your first bar, including rests, is preserved when enabled.
4. Play the audio and download MIDI or WAV. Change **Take seed** for a different sample; the same seed, chords, melody and variation reproduce the same notes.
5. Move **Look inside a note step**, then inspect the input encoding, attention, note probabilities and hidden activations below the composition. Choose a decoder block, attention head or piano role to explore it.

The gold notes are model melody, teal notes are accompaniment and violet notes are your seed. The inspection slider replays recorded frames; it does not seek the audio player. Draft setting changes apply when you compose again.

The probabilities are captured during actual decoding. Attention and activations come from an additional causal pass through the same trained layers, with a probability agreement check shown under **Take details and readout verification**. Future frames are masked. Attention weights and unnamed hidden channels show parts of the computation, not a complete causal explanation of a musical choice. **Download trace** saves the numeric arrays; **Download take settings** saves the settings and verification result.

All processing stays local. The app does not retrain or alter the model. Notebook section **14. Look Inside the Model** contains the inspection code; the original training and command-line generation functions are preserved.

On another PC, install `requirements.txt` first. The tested Streamlit version is pinned because older versions had a [layered-chart rendering bug](https://github.com/streamlit/streamlit/pull/11911).

The trained inference checkpoint is at `runs/pianogen/best.pt`, saved at epoch 23 after 8,579 updates. It contains the full 1,985,040-parameter model. The app selects it automatically. The earlier CPU test checkpoint remains in `runs/smoke/`.

Generate MIDI and WAV directly:

```powershell
.\.venv\Scripts\python.exe main.py generate --checkpoint runs/pianogen/best.pt --chords "C G Am F" --tempo 100
```

Files are saved as `outputs/piano.mid` and `outputs/piano.wav`. Audio uses the installed FluidSynth in `tools/` and the SoundFont in `soundfonts/`. Without those, PrettyMIDI supplies a synthesized preview.

## Data and training

Your downloaded dataset remains in `POP909-Dataset-master/POP909/`. Full preprocessing is already finished in `data/processed/`: 11,912 training, 1,535 validation and 1,383 test windows. Songs are split before windowing, and alternate MIDI versions are excluded. The third beat-annotation column marks downbeats; only regular four-beat windows are used.

If rebuilding missing processed data:

```powershell
.\.venv\Scripts\python.exe main.py preprocess
```

A quick CPU training check uses 40 training examples and a smaller model:

```powershell
.\.venv\Scripts\python.exe main.py train --smoke --run-dir runs/quick_test
```

For full training, copy `PianoGen.ipynb`, `main.py`, `app.py`, `train.slurm`, `requirements.txt`, this README and `data/processed/` to one project folder on the cluster. The updated ZIP contains these files and the raw dataset. Create its Linux environment after loading the university's Python/CUDA modules:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Use the university-recommended CUDA-enabled PyTorch build.
sbatch --partition=YOUR_GPU_PARTITION --account=YOUR_ACCOUNT train.slurm
```

Replace the partition/account placeholders; omit the account option if unnecessary. The script requests one GPU, four CPUs, 16 GB RAM and four hours. GPU execution and live SLURM submission cannot be tested on this PC.

Training saves `runs/pianogen/best.pt`, `last.pt` and `metrics.csv`. The CSV records training loss, validation loss and onset F1. Class weights help with sparse note onsets; validation and sampling undo that weighting. Checkpoints save the optimizer and completed epoch, so resubmitting resumes there. To extend training, increase `EPOCHS` in the notebook's parameter cell. The launcher executes only cells tagged `definitions`, so the SLURM job runs the full model rather than the notebook's example cells.

Copy the cluster's `runs/pianogen/` folder back to this project's `runs/` folder, then select its `best.pt` in the app. Previous checkpoints and processed arrays remain compatible.

## Basic evaluation

```powershell
.\.venv\Scripts\python.exe main.py evaluate --checkpoint runs/pianogen/best.pt
```

This writes `reports/evaluation.json` with held-out test loss, onset F1, chord-tone compatibility, pitch diversity, polyphony, silence and variation between three generated samples. Chord compatibility excludes silence and no-chord sections. Listen to the outputs too: these measurements do not establish musical quality or originality.

Timing is quantized to sixteenth notes. Velocities are fixed; pedal and expressive timing are not modeled. Earlier reports and outputs remain as run history. The Python-only project is backed up in `outputs/PianoGen-before-notebook.zip`. The pre-download workspace is backed up in `outputs/before-github-d83131cf.zip`.

Dataset: Wang et al., *POP909: A Pop-song Dataset for Music Arrangement Generation*, ISMIR 2020. See the downloaded dataset's README and LICENSE.


## Downloaded trained model

Source: https://github.com/PrashunKafle/FINAL-PROJECT-AI-TOOLS-AND-FRAMEWORK, commit `d83131cf0d422a1b6835dcd3db3195bb0e70e5a6`. An exact copy of the nine repository files is saved in `outputs/github-d83131cf.zip`. The local notebook remains the implementation source, with `main.py` as its short launcher.

GitHub includes `best.pt` for inference, but not the optimizer checkpoint or original training CSV. Use `last.pt` from the cluster to resume training. Local evaluation results are saved separately from any cluster training results.
