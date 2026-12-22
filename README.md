# ArtBox

ArtBox is a web app that analyzes paintings and groups similar ones together, to help plan an exhibition.

Upload your images, and ArtBox predicts four features for each painting:

| Feature | Categories |
| --- | --- |
| Medium | Oil, Acrylic, Pastel, Watercolor |
| Theme | Heritage, Nature, People, Architecture, Daily Life |
| Color | Warm, Cool, Neutral |
| Style | Realism, Abstract, Impressionism, Expressionism |

It then arranges the paintings into up to four groups.

## Screenshots

### 1. Predicted features

![Four analyzed paintings with their medium, theme, color, and style](docs/images/features.png)

### 2. Grouping results

![Grouping results from the Genetic Algorithm, with quality and constraint violations](docs/images/results.webp)

### 3. Category guide

![Category guide explaining the 16 categories](docs/images/category-guide.webp)

## How to run

### What you need

- [Python](https://www.python.org/downloads/) 3.10 or later. On Windows, select **Add Python to PATH** during installation.
- An internet connection for the first run
- About 3 GB of free disk space for the libraries and the CLIP model

The trained models are already included in `backend/models`, so you don't need the dataset or Google Drive.

### Steps

**1. Download the project.** Select **Code**, then **Download ZIP** on this page, and extract the file.

**2. Open a terminal in the project folder**, the one that contains `run_windows.bat`.

**3. Start the app.**

Windows (PowerShell):

```powershell
.\run_windows.bat
```

macOS or Linux:

```bash
bash run_mac_linux.sh
```

The script creates a virtual environment, installs the libraries, and starts the server. The first run takes longer.

**4. Open <http://127.0.0.1:8000> in your browser.** Keep the terminal open while you use the app. Press **Ctrl + C** to stop it.

### Start it faster next time

After the first run, you can skip the installation step.

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

macOS or Linux:

```bash
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

### Common problems

| Problem | Solution |
| --- | --- |
| `run_windows.bat` is not recognized | Make sure you are in the folder that contains it, and type `.\` before the name. |
| `python` is not recognized | Install Python with **Add Python to PATH** selected, then open a new terminal. |
| Port 8000 is already in use | Close the other ArtBox terminal, or use the faster command with `--port 8001` and open <http://127.0.0.1:8001>. |
| The first analysis is slow | CLIP (about 1.7 GB) is downloading. This happens once. |

## How to use

1. Upload 4 to 500 images (JPG, PNG, WebP, BMP, or TIFF), up to 20 MB each.
2. Choose a grouping method, **CSP** or **GA**.
3. Select **Extract artwork features** and review the labels.
4. Select **Generate artwork groups** to see the results and download them as CSV files.

## How it works

**Features.** [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) turns each image into numbers, and a linear probe we trained for each feature predicts its label. For medium, the app also chooses Pastel when CLIP's own zero-shot prediction is at least 90% confident.

**Similarity.** Two paintings are compared by how many of the four features they share. Sharing three of four gives a similarity of 0.75.

**Grouping.** Paintings in the same group must share at least one feature, and each group has a maximum size.

| Method | How it works |
| --- | --- |
| Constraint Satisfaction (CSP) | Searches for a grouping that follows every rule. It may find no solution or run out of time. |
| Genetic Algorithm (GA) | Improves random groupings over many generations. The best one it finds may still break a rule. |

On the results page, **C2** counts paintings above the group size limit, and **C3** counts pairs that share no features. Both are 0 in a valid grouping.

The predictions can be wrong. The scores compare the possible labels and are not the probability that a prediction is correct.

## Project structure

```text
backend/               FastAPI server, feature extraction, CSP and GA
backend/models/        Trained linear probes
frontend/              Web pages, styles, and scripts
docs/images/           Screenshots
ArtBoxModels_V3.ipynb  Training and experiments (Google Colab)
```

The notebook reads its data from our Google Drive, which is not included here. You only need it to repeat the experiments.

## Run the tests

After the first run, on Windows (PowerShell):

```powershell
cd backend
..\.venv\Scripts\python.exe -m unittest test_solvers test_pastel_rule
```

On macOS or Linux, use `../.venv/bin/python` instead.

## Team

- Asayil Alnifiai
- Joud Saleh
- Roaa Alsulami
- Sawsan Omar

## Data sources

The datasets are not included in this repository. We used them for academic, non-commercial purposes only.

| Dataset | Used for | License |
| --- | --- | --- |
| [OpenBrush-75K](https://huggingface.co/datasets/Trever896/openbrush-75k) by jaddai | Training the linear probes and testing the grouping | MIT, as stated on the dataset page |
| [Painting Medium Types](https://universe.roboflow.com/try-0vfdd) on Roboflow Universe | Training and testing the medium classifier in the notebook | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [The Met Collection](https://metmuseum.github.io/) | Additional medium experiments in the notebook | Open Access, public domain images |

**Changes to Painting Medium Types:** we created our own train, validation, and test split (about 70/20/10), and checked the images for corrupted files and duplicates.

All rights to the original artworks remain with their respective owners.

## Acknowledgments

Thank you to the artists, to the contributors behind the OpenBrush collection and the Roboflow medium dataset, and to the developers of [CLIP](https://github.com/openai/CLIP), [PyTorch](https://pytorch.org/), [scikit-learn](https://scikit-learn.org/), and [FastAPI](https://fastapi.tiangolo.com/).
