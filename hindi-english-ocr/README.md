# Mini Pini OCR

Reads Hindi and English, printed or handwritten, from a photo. Runs on the device itself, without internet. Every version is far below the 50 MB limit.

## Versions
Ready to use in [`packages/`](packages/): unzip, `pip install -r requirements.txt`, `python minipini.py photo.jpg`.

| Version | Whole package | One bill, one server processor core |
|---|---|---|
| **Mini Pini Fast** | 6.4 MB | 1.0 s |
| **Mini Pini** | 18.8 MB | 2.4 s |
| **Mini Pini Max** (same reader, not shrunk to 8 bits) | 33.5 MB | 4.7 s |

## Results
Letters wrong / items read perfectly, in %, as the finished scanner reads (dictionary on). Lower is better for the first number.

| Test | Items | Fast | Mini Pini | Max | Best ready-made small model |
|---|---|---|---|---|---|
| Messy real Hindi words | 159 | 7.1 / 78.0 | 5.9 / 78.6 | 5.8 / 80.5 | 50.3 |
| Neater Hindi handwriting, words | 1,000 | 4.4 / 80.9 | 3.4 / 84.1 | 3.4 / 84.3 | 46.6 |
| Printed Hindi words | 1,000 | 0.5 / 98.5 | 0.3 / 98.8 | 0.3 / 98.9 | 6.6 |
| Real English handwriting, lines | 1,000 | 8.9 / 39.5 | 8.0 / 41.3 | 7.8 / 42.7 | 15.2 |

Against Claude, which read the same 60 English lines and 60 neat Hindi words blind (letters wrong, %):

| | Claude | Fast | Mini Pini |
|---|---|---|---|
| Neater Hindi handwriting | 2.7 | 3.0 | **2.2** |
| Real English handwriting | **8.1** | 12.6 | 11.9 |

24 computer-made bills: 95.7% (Fast) and 95.4% (Mini Pini) of table cells exactly right and in place; every total, date, shop name, bill number, phone and GST number right.

### Read these numbers with care
- **Real shop bills in quick handwriting do not work well yet.** The first one tried came out with broken quantities, sizes, two wrong amounts and unreadable item names. The English test is mostly full sentences; only 28 of its 1,000 lines are plain numbers. Of the handwritten numbers with 3 or more digits in it, only 53 of 84 are read exactly.
- 60 items is a small sample: the Hindi result against Claude means "about level", not "better".
- Messy-Hindi labels were typed by Claude, so no comparison with Claude is possible there.
- The rounds and the final blend were chosen with these same tests, which flatters the results slightly.
- The bill photos are computer-made. No real invoices were available for testing.
- Many test labels contain mistakes, so 0% is not reachable.
- Ready-made models were measured earlier in the project without a dictionary, some on part of each test set.

## What it gives back
Text, headings, paragraphs, lists, tick boxes, newspaper columns, tables, QR codes, and for bills: shop, number, date, customer, phone, GST number, items, tax and total, with the sums checked. Output as Markdown, text, JSON, CSV, Excel or a PDF with searchable text. Photos that are sideways, upside down, tilted or taken at an angle are put right first.

## Phone app
[`web/`](web/) is a web page that does all of this in the browser except tick boxes, QR codes, Excel and PDF. The picture never leaves the device.

## How it works
1. **Line finder**: PP-OCRv6 tiny detector (1.8 MB, Apache 2.0, unchanged).
2. **Reader**: PP-OCRv6 recogniser, retrained with a new 198-character Hindi + English output layer and twice the horizontal detail. Small: 3.0 M parameters. Medium: 15.5 M.
3. **Dictionary** (0.4 MB): how common each Hindi and English word is; settles unclear letters.

What helped most: reading 1.6 million unlabelled real Hindi words with the model itself and training on the confident ones, four rounds; varied and recombined handwriting so it could not learn pages by heart; and teaching the small model from the big one's soft answers.

The diary with every score and mistake is in [`docs/PROGRESS.md`](docs/PROGRESS.md).

## Folders
| Folder | What |
|---|---|
| `packages/` | the three finished versions |
| `src/` | data building, training, self-labelling, export, shrinking, scanner, tests |
| `web/` | phone app |
| `colab/` | scripts that run the GPU jobs on Google Colab and shut the machine down afterwards |
| `checkpoints/` | weights (half precision, PyTorch): `small_final.pt`, `medium_final.pt` and earlier rounds |
| `claude_test/` | blind test: Claude's readings against the model's on the same images |
| `results/` | training logs |

## Data and licences
Data sets are **not** in this repository. Used for training: IIIT-INDIC-HW-WORDS and IIIT-INDIC-HW-WILD (CC BY 4.0), Mozhi, GNHK (CC BY 4.0), IAM, IMGUR5K and CVL (research, non-commercial), NoTeS (Apache 2.0), HierText (CC BY-SA 4.0), historical English line scans, Bentham and SROIE (CC BY 4.0), IAM On-Line (CC BY-NC 4.0), GoBo (non-commercial research), Hindi and Simple English Wikipedia text, and synthetic lines. Because some sources are non-commercial, treat the weights as **non-commercial**. Base models: PaddleOCR PP-OCRv6 (Apache 2.0).
