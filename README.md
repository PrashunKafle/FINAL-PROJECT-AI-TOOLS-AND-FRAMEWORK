# PianoGen: A Chord-Conditioned Generative AI Piano Composer

**CSC 478 — AI Tools and Frameworks | Final Semester Project**

**Author:** Prashun Kafle

## Project Overview

PianoGen is a generative AI project designed to create original piano compositions based on chord progressions provided by the user.

The main goal of this project was to build and train a transformer-based model that could learn musical patterns, melodies, harmonies, and rhythms from existing piano compositions. Instead of simply playing the chords provided, the model generates new music containing both melody and accompaniment.

The project also includes a Streamlit frontend that allows users to interact with the trained model, listen to generated compositions, and visualize how the model processes musical information.

## Dataset and Preprocessing

The model was trained using the [POP909 dataset](https://github.com/music-x-lab/POP909-Dataset), which contains 909 piano arrangements in MIDI format with corresponding chord annotations.

Preprocessing was performed using Python and PrettyMIDI.

- Extracted musical notes from MIDI files, including separate melody and accompaniment tracks.
- Represented 88 piano keys using three states: **OFF**, **ONSET**, and **HOLD**.
- Divided compositions into eight-bar sequences, with 16 time steps per bar (128 time steps total).
- Aligned chord information with the corresponding musical notes.
- Split the processed data into training, validation, and testing sets.

This converted the musical information into numerical sequences that could be used to train the transformer.

## Model Architecture

The generative model was developed using PyTorch and a transformer-based architecture.

**Model specifications:**

- Transformer layers: 4
- Attention heads: 6
- Embedding dimension: 192
- Piano keys represented: 88
- Musical roles: Melody and accompaniment
- Output states: OFF, ONSET, HOLD

The model processes previous notes and chord information through learned embeddings and positional information.

Multi-head self-attention allows the model to learn relationships between musical events, while a causal attention mask prevents it from looking at future notes during generation.

The output layer predicts the state of each piano key for both melody and accompaniment, allowing the model to generate multiple notes simultaneously.

## Model Training

The transformer was trained using PyTorch and SLURM.

- **Optimizer:** AdamW
- **Loss Function:** Categorical cross-entropy
- **Evaluation Metrics:** Training loss, validation loss, and onset F1 score
- **Checkpoint Selection:** Best model selected based on validation loss

During training, the model learned to predict upcoming musical events using previous note sequences and chord information.

The trained model checkpoint is included in the repository at `runs/pianogen/best.pt`.

## Music Generation and Streamlit Interface

After training, the model generates an eight-bar piano composition from a user-provided chord progression.

It predicts musical events sequentially using the chords and previously generated notes. The resulting composition is converted into a MIDI file and rendered into playable piano audio.

The Streamlit interface was developed to make the model easier to understand and demonstrate.

It includes features for:

- Entering chord progressions and selecting presets.
- Adjusting the tempo and generation settings.
- Generating and listening to piano compositions.
- Downloading the generated MIDI output.
- Visualizing piano notes, model architecture, attention patterns, and other internal model information.

The frontend was especially important for this project because showing the code alone would not have been an effective way to demonstrate how the model works.

## Repository Structure

| File / Folder | Description |
|---|---|
| `PianoGen.ipynb` | Main notebook containing the model architecture, preprocessing, training, and generation code. |
| `main.py` | Command-line entry point for preprocessing, training, generating, and evaluating. |
| `app.py` | Streamlit frontend for interacting with and visualizing the model. |
| `train.slurm` | SLURM script for GPU training. |
| `requirements.txt` | Python dependencies required for the project. |
| `data/processed/` | Directory containing processed training data. |
| `runs/pianogen/best.pt` | Saved trained model checkpoint. |
| `soundfonts/` | SoundFont resources used for piano audio rendering. |
| `.streamlit/` | Streamlit configuration files. |

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/PrashunKafle/FINAL-PROJECT-AI-TOOLS-AND-FRAMEWORK.git
cd FINAL-PROJECT-AI-TOOLS-AND-FRAMEWORK
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit application

```bash
streamlit run app.py
```

The application uses the saved model checkpoint to generate piano compositions.

Audio rendering may require additional audio software, such as FluidSynth, depending on the environment.

### 4. Command-line generation (optional)

```bash
python main.py generate --chords "C G Am F" --tempo 100 --checkpoint runs/pianogen/best.pt
```

This generates a piano composition using the provided chord progression and saves the output.

### 5. Training (optional)

The repository also includes a SLURM script for training on a GPU.

```bash
sbatch train.slurm
```

Retraining requires the original POP909 dataset and the corresponding preprocessing setup.

## Challenges and Lessons Learned

One of the biggest challenges during this project was integrating all the components into a complete working system. Most of my previous projects were smaller in scale, so I used ChatGPT to help plan the architecture and connect the different parts of the model. I also took inspiration from the code and examples covered in class.

Another challenge was working with Codex. At one point, the implementation deviated significantly from my original project goals, and I decided to start over. Applying the five principles of prompt engineering covered in class helped me provide clearer instructions and keep the development process focused.

I also initially developed the project locally in VS Code before transferring it to SLURM for training.

## Results and Conclusion

The final model was able to generate recognizable piano compositions from chord progressions, including both melody and accompaniment. The music sounded like an actual piano composition rather than simply a random sequence of notes.

The project helped me better understand transformer architectures, self-attention, sequential predictions, and how generative AI can be applied to music.

I also learned a lot about pianos and music theory, particularly how chords, melodies, harmonies, and rhythms work together.

Although there is still room for improvement in the quality and structure of generated music, the main objective of the project was accomplished.

## AI Assistance Acknowledgment

I used ChatGPT to help plan the project architecture, integrate different components of the model, develop the Streamlit frontend, and assist with formatting and grammar in the project documentation. I also used Codex for coding assistance and debugging throughout the development process.

## References

Wang, Z., Chen, K., Jiang, J., Zhang, Y., Xu, M., Dai, S., Bin, G., & Xia, G. (2020). *POP909: A Pop-song Dataset for Music Arrangement Generation*. Proceedings of the 21st International Society for Music Information Retrieval Conference (ISMIR).

**Dataset:** https://github.com/music-x-lab/POP909-Dataset
