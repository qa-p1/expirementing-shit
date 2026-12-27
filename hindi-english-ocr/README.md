# Mini Pini OCR

Hindi + English text reader, small enough for a phone.

Goal: read printed and badly handwritten Hindi and English about as well as a large AI model, in **under 50 MB** and as small as possible, on slow hardware.

Work in progress. The running diary, with every score and mistake, is in [`docs/PROGRESS.md`](docs/PROGRESS.md).

## How it works
1. **Line finder**: PP-OCRv6 tiny detector (1.8 MB, Apache-2.0, unchanged).
2. **Reader**: PP-OCRv6 recogniser retrained by us, with a new 198-character Hindi + English output layer and twice the horizontal detail. Two sizes: *small* (3.0 M parameters, 3.5 MB in int8) and *medium* (15.5 M parameters, about 16 MB expected in int8).
3. **Dictionary** (0.4 MB): word-frequency list for Hindi and English that settles unclear letters.

## Versions (sizes measured on early checkpoints)
| Version | Reader | Whole package |
|---|---|---|
| Mini Pini Fast | small, int8, 3.5 MB | about 5.7 MB |
| Mini Pini | medium, int8, 16.4 MB | about 18.5 MB |
| Mini Pini Max | medium, fp16, 31.2 MB | about 33.5 MB |

## Folders
| Folder | What |
|---|---|
| `src/` | data building, training, self-labelling, export, compression, page reader, tests |
| `colab/` | scripts that run the GPU jobs on Google Colab and shut the machine down afterwards |
| `checkpoints/` | milestone weights (half precision, PyTorch) |
| `results/` | training logs |
| `claude_test/` | blind test: Claude's own readings against the model's on the same images |

## Rebuild from nothing
`src/corpus.py` (text) → `src/synth.py` (printed lines) → `src/real.py` (real datasets to shards) → `src/build_tests.py` → `src/train.py` → `src/pseudo.py` (self-labels) → `src/export.py` → `src/compress.py`.

## Data and licences
Datasets are **not** in this repo. Used for training: IIIT-INDIC-HW-WORDS and IIIT-INDIC-HW-WILD (CC BY 4.0), Mozhi, GNHK (CC BY 4.0), IAM and IMGUR5K (research / non-commercial), NoTeS (Apache-2.0), historical English line scans, Bentham-HTR and SROIE (CC BY 4.0), IAM On-Line (CC BY-NC 4.0), GoBo (non-commercial research), Hindi and Simple English Wikipedia text, and our own synthetic lines. Because some sources are non-commercial, treat the weights as **non-commercial**. Base models: PaddleOCR PP-OCRv6 (Apache-2.0).
