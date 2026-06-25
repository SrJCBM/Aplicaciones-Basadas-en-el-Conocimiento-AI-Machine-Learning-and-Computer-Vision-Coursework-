# AI, Machine Learning and Computer Vision Coursework

Academic repository with coursework and practice exercises for artificial
intelligence, statistics, machine learning, image processing and neural
networks.

## Structure

```text
.
|-- 1P/                  # Search, heuristics and logic reasoning
|-- 2P/                  # Statistics, regression, clustering and neural nets
|-- 3P/                  # Image processing and deep learning
|-- taller1.py           # Blocks world search tree generated with Graphviz
|-- mundo_bloques_tree   # Graphviz output file
`-- mundo_bloques_tree.dot
```

## General Requirements

The exercises use different languages and libraries:

- Python 3.10+ or Python 3.12 for newer scripts.
- R and RStudio for `.R` files.
- A C++ compiler for `.cpp` and `.CPP` files.
- SWI-Prolog for `.pl` files.
- Graphviz for `.dot` diagrams.

Heavy dependencies vary by folder. Check each internal `README.md` before
running a practice.

## Repository Hygiene

Virtual environments, large datasets, trained models and generated results
should not be committed. This repository includes a `.gitignore` configured to
exclude:

- `.venv/`
- `__pycache__/`
- image datasets
- `.keras` models
- `.npy`, `.rar` and temporary output files
- training result folders

If trained models or datasets need to be shared, use external links such as
Google Drive, Kaggle, Hugging Face or GitHub Releases.

## Quick Start

Python example:

```bash
python taller1.py
```

R example:

```r
source("2P/Knn01.R")
```

C++ example:

```bash
g++ 2P/PERCEPT.CPP -o percept
./percept
```

## Maintenance Notes

The scripts keep their educational style: several of them print intermediate
results, show plots or open image windows. A future improvement would be to
separate reusable functions, input data and reports/notebooks.
