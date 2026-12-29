# Progress diary (UTC, 27 Dec 2026)

All numbers are % of letters wrong (lower is better) unless noted. Test images are never trained on.

| Model | Messy real Hindi (159 words) | Neater Hindi (1000 words) | Printed Hindi (1000) | Real English handwriting (1898 lines, model rows use the first 1000) |
|---|---|---|---|---|
| Tesseract best (subsets) | 79.9 | 86.9 | 10.8 | 60.8 |
| PP-OCRv5 Devanagari mobile (subsets) | 50.3 | 46.6 | 6.6 | - |
| PP-OCRv6 small, ready-made (500 lines) | - | - | - | 15.2 |
| Qwen3-VL-8B (200 English lines) | 77.0 | - | - | 14.7 |
| Surya OCR 2.5 | 77.7 | - | - | - |
| indic-ocr-0.9b (200 English lines) | 86.2 | - | - | 26.2 |
| **small, round 1** (60 min on L4) | **18.8** | **5.0** | **1.1** | **12.0** |
| **medium, first 6 min** (A100) | **16.5** | 5.3 | 2.3 | **10.7** |
| **medium, 38 min** (A100) | **11.2** | **4.0** | 1.6 | **9.3** |
| **medium, 55 min** (A100) | **10.1** | **4.1** | **1.2** | **9.0** |

## Claude on the same images (60 random items each, read blind)
| | Claude | small round 1 (at ~40 min) + dictionary |
|---|---|---|
| Neater Hindi | 2.7 | 3.3 |
| Real English handwriting | 8.1 | 16.6 |

Some of Claude's "errors" are mistakes in the test labels, so 0 is not reachable.

## Known limits
- The messy-Hindi labels were typed by Claude and unreadable words were skipped, so that set is small, slightly easy, and cannot be used to compare against Claude.
- Invoice photos in the test are computer-made.

## What was learnt
- Extra padding on the right hurts short words: batch only lines of similar width.
- `cudnn.benchmark` is very slow here because line widths vary a lot.
- Self-labelling works: model + Hindi dictionary, keep only confident words. 40 of 40 sampled labels were right.
- An A100 is 2.7x faster than an L4 for this model but costs 3.5x as much.
- Colab uploads: pieces of 60 MB or less.
- A 0.4 MB dictionary lifts fully correct messy Hindi words from 36.5 % to 47.8 %.

## Extra English handwriting added for round 2
English was behind because it had about 88,000 real handwritten lines against 1.6 million real Hindi words. Added:
- IAM On-Line pen strokes drawn as ink on many papers: 61,000 images (`src/ink.py`)
- GoBo, 40 writers, words rebuilt into lines: 29,700 (`src/gobo.py`)
- Bentham manuscripts: about 10,700 lines, and SROIE shop receipts: 44,800 pieces (`src/more.py`)

## Features (`src/minipini.py`)
Tables, headings, lists, tick boxes, two-column order, bill fields with sums checked, QR codes, straightening of tilted, sideways and upside-down photos. Output as text, Markdown, JSON, CSV, Excel and searchable PDF.
On 24 computer-made bill photos: 92.9 % of table cells exactly right and in place, total right on 24 of 24, GSTIN on 18 of 24.
- CVL, 311 writers: about 9,800 lines, three paper versions each. Its labels had no punctuation, so it was voted back in from what the model read across all writers of the same passage (`src/cvl.py`).

## Shrinking to 8 bits
Keeping the 27 smallest layers in full precision costs 0.2 MB and removes most of the loss (110 items per set, so about 1 point of noise):
| medium | Size | Messy Hindi | Printed Hindi | English handwriting |
|---|---|---|---|---|
| not shrunk | 62.3 MB | 10.8 | 1.1 | 9.9 |
| chosen (`src/compress.py`) | 16.6 MB | 10.5 | 0.8 | 10.3 |

## Phone app (`web/`)
A web page that does the whole job on the device: line finding, reading, dictionary, tables, columns, bill fields with sum checks. Nothing is uploaded. `web/site/worker.js` is a port of `src/minipini.py`.
- Same 24 computer-made bills: 93.3% of table cells exactly right in the browser, 93.8% on the desktop with the same small reader, 95.2% on the desktop with the big reader (`web/feat.sh`, `src/feat_eval.py`).
- One bill takes about 4 s with the small reader and 8 to 11 s with the big one, on one server core.
- Photos taken at an angle: the browser version works out the slope of the text lines across the page instead of looking for paper edges.
- Not in the browser version yet: tick boxes, QR codes, PDF and Excel files.
- The engine (`onnxruntime-web` 1.31.1) and the model files are not in this folder; copy them next to `index.html`.

## Round 2 of the big model, and why English got stuck
Without dictionary, letters wrong / items exactly right:
| | Messy Hindi | Neater Hindi | Printed Hindi | English handwriting |
|---|---|---|---|---|
| Round 1 | 9.2 / 66.7 | 3.8 / 82.6 | 0.9 / 96.7 | 9.2 / 34.9 |
| Round 2 | **7.5 / 72.3** | 3.9 / 81.5 | 1.2 / 95.9 | 8.9 / 35.0 |

- Averaging the weights of both rounds did not help.
- English: 0.1% of letters wrong on lines it trained on, about 8% on new writers. It learned its small sets by heart (5,882 GNHK lines, shown about 60 times per round).
- Round 3 answers that with `augh()` (slant, wobble, pen thickness, low resolution, shadows, ruled lines, hidden bits) and `recombine()` (lines rebuilt from words of neighbouring lines; word positions come from the model itself, `src/cuts.py`).
- First try of round 3 made printed Hindi worse (1.2 to 2.2): word cuts left slivers of neighbouring letters at the edges, so the model learned to ignore strokes there and dropped first letters. Cuts are now made only at clean gaps.
- Lone marks such as a danda, cropped 4 to 9 pixels wide, were stretched in training but not when reading. Very narrow crops now get blank paper around them everywhere (`pad()`), and `src/short.py` adds such samples. On 1,000 printed Hindi words, letters wrong / exact: round 2 of the big model 1.26 / 95.6 to 0.36 / 98.8, small model 1.54 / 94.8 to 0.80 / 97.3. The bill test did not change beyond noise.

## Rounds 3 and 4, and the final small model
Full size, no dictionary, no padding fix; letters wrong / exact:
| | Messy Hindi | Neater Hindi | Printed Hindi | English handwriting |
|---|---|---|---|---|
| Round 3 | 7.0 / 74.8 | 3.7 / 82.6 | 0.6 / 97.7 | 8.3 / 39.4 |
| Round 4 (19,600 new HierText lines, thousands of writers) | 6.5 / 76.1 | 3.6 / 83.4 | 0.3 / 98.9 | 8.4 / 38.4 |

(Round 4 was scored with the padding fix, round 3 without; it only matters for printed Hindi.)
- The average of both rounds' weights is the final big reader: with 8 bits and dictionary 5.9 / 3.4 / 0.3 / 8.0 against 6.0 / 3.3 / 0.3 / 8.4 for round 4 alone.
- English stopped improving at about 8.4 although the new writers were very different. More rounds of this kind are not expected to help.
- Small reader, 80 minutes, taught by round 4: messy Hindi 18.8 to 8.2, neater 5.0 to 4.7, printed 1.1 to 0.6, English 12.0 to 9.3.
- GST numbers: letter O against digit 0 is settled by the fixed pattern of the number. Row numbers: between 3 and 5 there can only be a 4.

## First real bill: why the low error rate did not show
A quickly handwritten garment bill on ruled paper (not stored here).
- The exam did not match the job. English test: 1,000 lines, 28 plain numbers, 3 ending in a double zero.
- The warning was there and was missed: 15.2% of letters wrong on lines with 3+ digits against 7.0% on lines without digits; 53 of 84 longer numbers read exactly.
- Training had about 40 handwritten GNHK lines ending in 00 and 30 like `28/34`. Shop shorthand (a wave for 00, a slanted 1, sizes as `28/34`, a scribbled Pc) was nearly absent.
- Shrinking is not the cause: the full-size reader makes the same mistakes.
- Line finding was fine. Table building was not: row number, quantity and unit ended up in one column, and size, item and rate in another.
- The scanner also read the printed, partly upside-down pattern on the pad's cover, and did not use the sums to correct amounts (80 x 310 = 24,800, not 2,480).

## Lost lines on a neat Hindi page
A user's phone dropped 2 of 23 lines (10.2% of letters wrong; 1.0% on the lines it kept). Tight lines were glued into one tall block, which the reader could not read and the scanner then dropped silently.
- Blocks taller than one line are now split (`Detector.split` in `src/ocr.py`, `split` in `web/site/worker.js`); the app says when a line could not be read.
- `src/stress.py`: 36 blurred, tilted, darkened and compressed variations of the page. Phone version: 3 had lost lines or 5 to 10% wrong before, none after; worst case 9.5% to 2.9%.
- Other pages (40 English, 40 Hindi) and the bill tests did not change.

## Version 2: new exam and new data (no GPU used so far)
New sources: ICDAR 2024 handwriting sets of IIIT Hyderabad (3,500 full pages each in Hindi and English by writers from all over India, 85,000 English words) and NIST Special Database 19 (83,502 handwritten numbers, about 3,000 writers; `src/nist.py`).

Version 1 on the first samples of the hard exam (`src/hard.py`), letters wrong / words wrong:
| | Items | Fast | Mini Pini |
|---|---|---|---|
| Full Hindi pages | 24 | 22.5 / 49.7 | 20.4 / 45.6 |
| Full English pages | 24 | 13.9 / 35.4 | 14.0 / 35.1 |
| Single English words, Indian writers | 800 | 7.6 / 21.5 | 7.1 / 20.8 |
| Handwritten numbers | 800 | 3.1 / 14.8 | 3.5 / 16.0 |

- Part of the page errors is the answer sheet's fault: page numbers are not on it, and one sheet belongs to another page.
- The rest has clear patterns: the Indian cursive r read as n (most common English mistake), and in Hindi त/न, क/फ, ी/ो.
- 300 pages per language are locked as the exam. The others are cut into labelled lines (`src/pages2lines.py`).

### Handwritten bills without printed columns (scanner only, no training)
- `decor()`: a brand name printed all over a cover is recognised (same word many times, spread both ways) and ignored. It had also fooled the straightening; `lean()` finds the tilt again from the rows that are left.
- `src/handbill.py` (also in `web/site/worker.js`): quantity x rate = amount decides which number is which. A number is corrected only when the two others prove it and the reading was close. Rows that do not work out are shown as read, never hidden. The written total is compared with the sum.
- One real bill, the one it was developed on: all numbers right with all three readers in the app. Unseen bills are the real test, still to come. The 24 computer-made bills are unchanged (phone 1,073 of 1,158 cells before and after).

### Training data prepared so far
| Set | Size | Source |
|---|---|---|
| Lines from full pages, writers all over India | 27,321 Hindi, 31,371 English | ICDAR 2024 HWD, IIIT Hyderabad |
| English words by Indian writers | about 77,000 | same |
| Handwritten numbers | about 70,000 (one group of 500 writers is exam only) | NIST Special Database 19 |
| Messy student notes with crossed-out words | 296 pages, 60 more are exam only | Student Messy Handwritten Dataset, RMIT (CC BY-NC) |
| Handwritten bill lines | 132,000 | `src/bills.py`, composed from 295,000 single digits (`src/bank.py`) and alphabets (`src/letters.py`) of about 2,760 people, plus real words |

Traps found while checking by eye:
- The "GoodNotes" set on Hugging Face is GNHK under another name. A cheque set contains IAM lines, which are in the exam. Neither is used.
- The word pictures come from the same pages as the page exam, so words from exam pages are held out.
- CVL digit strings have wide gaps that the answers leave out ("359 910" / 359910), so only their single digits are used.
- Word answers leave out visible commas and full stops; `src/repunct.py` puts them back.
- 10 of 363 alphabets had letters shifted by one after cutting. Found by letting every writer write known words and reading them.
- The Hindi word set used for version 1 has only 12 writers, which is why real pages were so much harder than its exam.

### 120 whole handwritten bills as a test (`src/billpage.py`)
Each bill is composed from one exam writer's own digits and letters, on ruled paper, tilted up to 7 degrees, with shadows. 60 were used to improve the sums logic, 60 others were made afterwards and only used to check it.

| Mini Pini reader (version 1 weights) | Found | Rows with quantity, rate and amount all right | Totals proven | Wrong totals claimed |
|---|---|---|---|---|
| First version of the logic, Fast reader | 49 of 60 | 224 of 341 | 23 | 1 |
| Now, the 60 used for improving | 60 of 60 | 300 of 341 | 40 | 0 |
| Now, 60 new ones | 60 of 60 | 325 of 367 | 34 | 0 |

The phone version gives the same answer as the desktop version on all 180 saved readings (`web/samebill.sh`).

### More real data found
- Real notebook handwriting in the Hindi script (Nepali pages, about 18,700 pieces, Hugging Face `thegauravgiri/nepali-ocr-dataset`, no licence stated, so the pictures are not passed on here). Answers are partly machine made; `src/nep.py` keeps a line only when the picture supports it.
- 531 real handwritten dates and numbers: exam only.
- 134 real Indian GST pharmacy invoices with hand-checked lines (CC BY 4.0): exam only (`src/pharm.py`).
- FUNSD+ office forms: 48,504 printed lines (`src/forms.py`).
- Hindi digits from the UCI Devanagari set, used in the bill lines.
- 1,275 pages without answers, read by version 1: 5,000 or so Hindi lines it is sure about are kept as training lines.
- Value for money: an L4 gives about 30% more training per unit than an A100 for this model.


### Straightening the page before sorting text into rows (`flatten()`)
On photos taken at an angle, one row of a wide bill could be split over two rows. Rows are now straightened first. If that changes nothing except the order, the page is left as it was.

| Same 101 real GST invoices (202 lines), Mini Pini reader, version 1 weights | Without | With |
|---|---|---|
| Item name found | 99% | 99% |
| Amount found | 100% | 100% |
| Name, quantity and amount together in one row | 80% | 88% |

Phone version, Fast reader, 34 of these bills (61 lines): 50 lines complete before, 54 now. Printed test bills (24 of 24 table shapes) and the 120 composed handwritten bills did not get worse. Neat Hindi page in 72 photo variations: 1 of 1,656 lines lost, 1.3% of letters wrong on average.

### Private exam
Version 2 is also scored on real shop bills that stay private. They are never stored here, and neither are models trained on them unless the owner agrees. They are split into new bills from known suppliers and suppliers never seen in training. Item names that could only be guessed are not counted; their numbers are, because quantity x rate = amount proves them.

## Version 2, trial run (L4, 105 minutes, 4.9 units)
Started from version 1's best big model. Letters wrong, in %:

| Hard exam | Version 1 | Trial |
|---|---|---|
| Hindi handwritten page lines | 9.19 | 3.90 |
| English handwritten page lines | 5.40 | 2.67 |
| Messy English | 6.81 | 5.42 |
| Bill lines | 7.71 | 2.66 |
| Numbers | 4.87 | 1.43 |
| Dates | 19.92 | 11.00 |
| English words | 6.84 | 1.37 |
| Hindi words, new writers | 6.7 | 8.3 (worse) |
| English lines, new writers | 8.15 | 8.9 (worse) |
| Hindi words, known style | 3.55 | 4.03 (worse) |
| Printed Hindi words | 0.33 | 0.85 (worse) |

Private shop bills, handwritten numbers right: known suppliers 65% -> 93%, suppliers never seen 68% -> 82%.

- Most common mistake on new bills: a slash read as 1. `CELLS=1 src/bills.py` makes dates, sizes and table rows with every kind of slash and printed lines between cells. On its own exam (`hx_cells`) the score went from 10.7 (version 1) to 4.4 before this data and 2.5 soon after.
- The older handwriting got worse because its share of the training pictures roughly halved. A falling learning rate did not repair it. The long run gives it a bigger share (`colab/v2b.sh`).
- Averaging the weights of version 1 and the trial half and half brings Hindi words from new writers back to version 1's level but loses 10 points on numbers of known suppliers, so it is no free win.
- Correction: the "Hindi words, new writers" test has only 159 words (1,000 letters), so differences of a point or two are mostly chance; version 1's own long runs moved between 6.8 and 7.8 from one check to the next. The page lines (700 lines, 16,143 letters, exam writers) are the reliable test for new Hindi writers: 9.19 -> 3.90. The English test (1,898 lines) is large enough: 8.15 -> 8.9 is a real loss.
- The long run at the same learning rate as before (5e-4) was stopped after 33 minutes: it only repeated the trial. New way: start from the half-and-half average of version 1 and the trial, and train at 1.5e-4. After 1,000 steps: English new writers 8.46 (stopped run 9.01), known Hindi hand 3.83 (4.19), Hindi page lines 4.41 (4.29), cells 2.18 (1.98).
- Sums logic: a row that already multiplies out exactly is never changed any more to fit a written total (that total itself may be misread). Trial reader on the 60 fresh composed bills: 349 of 367 rows fully right (version 1: 327), 40 totals proven, 0 wrong.

### Whole photo to table on private shop bills (`src/handbill.py`)
A row counts only when quantity, rate and amount stand together in one table row. The logic was improved on 30 training bills only; these are the 20 locked ones.

| | Rows right | Bills completely right |
|---|---|---|
| Version 1 reader, old logic | 42 of 76 | 4 of 20 |
| Trial reader, old logic | 57 of 76 | 10 of 20 |
| Trial reader, new logic | 67 of 76 | 16 of 20 |

New in the logic: a whole row read as one piece, an amount that landed one line lower, bills with one item, amounts ending in -00, a subtotal closing the items (discount, tax and parcel lines after it are not items), two bills on one page, and four-digit design numbers no longer read as sizes. Phone and desktop agree on all 280 saved readings.

Reading each line several times in different sizes and slants and combining the answers gains almost nothing (0 to 1 point), so it is not used.

### Gentle run (L4, 70 minutes, 3.2 units, learning rate 1.5e-4 from the averaged weights)
Letters wrong in %, version 1 / trial / gentle: Hindi page lines 9.19 / 3.90 / 4.19, English page lines 5.40 / 2.67 / 2.83, bill lines 7.71 / 2.66 / 2.83, numbers 4.87 / 1.43 / 1.70, cells 10.65 / not measured / 1.92, English new writers 8.15 / 8.9 / 8.48, known Hindi hand 3.55 / 4.03 / 3.83, printed Hindi words 0.33 / 0.85 / 0.55.
Whole private bills (phone size): 69 of 76 rows, 16 of 20 bills completely right. Printed test bills 96.2% of cells, all fields right on 24 of 24. Composed bills 351 of 367 rows, 47 totals proven, 0 wrong. This reader is used from now on; the small Fast reader is being trained from it.

## Round 3 of version 2: goals, written down before any training
The owner allows 60 more units. The goals are set high on purpose: about 60% fewer mistakes than the gentle run, so that falling a little short still halves them.

| Letters wrong, % (locked tests) | Now | Goal | Half of now |
|---|---|---|---|
| English handwritten page lines | 2.83 | 1.1 | 1.4 |
| Hindi handwritten page lines | 4.19 | 1.7 | 2.1 |
| Quick English notes, new writers (24 broken lines removed) | 7.84 (phone size) | 3.1 | 3.9 |
| Messy English with crossed-out words | 5.17 | 2.1 | 2.6 |
| Dates | 11.78 | 4 | 5.9 |
| Handwritten numbers | 1.70 | 0.7 | 0.85 |
| Bill lines | 2.83 | 1.1 | 1.4 |
| Private bills completely right | 16 of 20 | 20 of 20 | 18 of 20 |

- English test repaired: 24 of its 1,898 lines (1.3%) had two rows of writing under one line number, so the answer mixed the words of both. Without them the same reader scores 7.84 instead of 8.65. Old scores in this file still include them.
- What is left in that test: 0.2 points are spaces, 1.0 capital against small letters, 0.9 punctuation; 5.7 are really wrong letters and digits.
- The reader makes 0.9% mistakes on the training pages of that same collection and 7.8% on its test pages: it needs more different writers, not more repetition.

### New Fast reader (L4, 150 minutes, about 6.9 units, taught by the gentle run's big reader), 4.1 MB
| | Old Fast | New Fast |
|---|---|---|
| Private bills completely right | 8 of 20 | 15 of 20 |
| Rows right on them | 57 of 76 | 68 of 76 |
| Handwritten numbers right, known / new suppliers | 66% / 64% | 91% / 79% |
| Printed test bills, cells right (phone) | 96.0% | 96.5% |

### New data for round 3
- SSL-HWD (Apache 2.0): 265,000 single words of 795 writers plus 41,000 numbers and dates, read straight out of the 14.5 GB archive (`src/webzip.py`, `src/sslhwd.py`, `src/sslnum.py`). 40 more writers are exam only (`hx_ssl`: big reader 2.71, Fast before 2.93). Traps: some words are cut out sideways and one or more writers have answers shifted against their pictures; `src/sslclean.py` removes them. The exam is therefore a little easier than life.
- About 3,600 real phone photos of handwriting, nearly every one from another person (Hugging Face `arnaudstiegler/reddit_handwriting`), cut into lines (`src/redlines.py`). They have no answers; a big open vision model is being tested as a teacher (`src/teach.py`).
- Looked at and not used: `printed-handwritten-ocr` (Vietnamese fonts and IAM lines that are in the exam), several copies of GNHK and IAM, synthetic sets.
- `src/train.py --deep 6x336`: extra depth for the biggest model. It starts by adding exactly nothing (difference 0.0), 24.1 million weights, 48 MB as fp16.

### Teachers tested on the same 580 exam pictures (letters wrong, %)
| | Quick English | Messy English | Dates | Hindi pages | Pictures per second (L4) |
|---|---|---|---|---|---|
| Mini Pini (gentle run) | 7.86 | 4.06 | 9.81 | 5.40 | - |
| Qwen3.5 9B | 7.92 | 6.02 | 8.37 | 24.5 | 8.6, as FP8 15 to 17 |
| Qwen3.8 27B, 4 bit | 7.47 | 6.40 | 12.7 | 44.9 | 1.3 |
| Qwen4 35B-A3B, 4 bit | 7.92 | 4.88 | 14.4 | 26.0 | 1.5 |

- What counts is how good the answers are that the teacher is sure of. On the half of quick English where the 9B is sure (mean log probability above -0.1), it has 2.2% wrong letters where Mini Pini has 5.5%. Only those are used, only when they are not far from what our own reader sees, and numbers only when both agree (`src/redlabel.py`).
- 55,332 lines from real photos asked, 33,418 kept, 16,852 of them differ from the small reader's own text.
- A trap on the L4: this 9B keeps a state per picture; with its full-size weights only 7 to 9 pictures fit at a time. FP8 made it 2.3 times faster at the same quality.
- Claude read 40 random lines of the quick English exam without seeing the answers: 2.7% wrong, Mini Pini 6.6%. So the goal of 3.1% is about Claude's level.

### Hindi for round 3
- ICDAR 2024 word pictures: 77,900 with answers from 3,189 pages, exam pages left out. Their answers leave out visible commas and full stops; 3,433 were put back where two readers saw the same mark (`src/hiwords24.py`). New exam `hx_word_hi` (1,487 words from the locked pages): 2.83% wrong.
- 164,703 unlabelled words from the web (IIIT-INDIC-HW-WILD) and the contest's test pages: three of our readers vote, with a word list as judge; 134,681 kept (`src/hivote.py`, `src/hipick.py`).

### Dates
`DATES=1 src/bills.py`: 36,000 dates from real people's digits, with wide gaps, tiny raised zeros and straight strokes for slashes. A rule in both versions of the scanner (`fixdate`) tidies dates: 12.1% to 10.3% wrong on 500 real ones, nothing else changed on five other exams.

### New exam from real photos (`hx_real`)
81 lines from new people's photos, read by eye: big reader 7.21, small one 7.08. The bigger model is no better on new people: variety of writers is the limit, not size.

### Long run (L4, 510 minutes)
`colab/v3.sh`: Mini Pini and the deeper Max (24.1 million weights) learn in the same run; the smaller one also learns from the bigger one. Fast follows by itself (`colab/s5.sh`).

### After the first hour (10% of the run): much better on new people, and one design mistake found
Letters wrong in %, before / after one hour: dates 11.78 / 7.93, real photos 7.21 / 5.88, new writers' words 2.71 / 1.33, Hindi words 2.83 / 2.38, quick English 7.05 now. Hindi page lines 4.19 / 4.25 and bill lines 2.83 / 3.23 not better yet (the learning rate is at its highest).

- Max's extra depth had collapsed: its output was nearly the same at every position, so Max and Mini Pini scored exactly alike. Reasons: inputs not centred (large constant part), too high a learning rate, and only a leftover to learn. New design: a second reader on the same picture features (batch norm at the start, learns from the answers by itself, both learn from their average); Max's answer is the average of the two. In a 90 second test it learned to read from nothing.
- Bill lines had fallen from 9% to 5% of the pictures because so much new data was added; their weight was doubled.
- The run went on from the first hour's weights with both changes (437 minutes).

### Repaired run, first test (4,000 of about 32,000 steps)
Letters wrong in %, before round 3 / Mini Pini now / Max now: messy English 5.17 / 5.16 / 5.15, dates 11.78 / 8.21 / 8.27, numbers 1.70 / 1.22 / 1.22, bill lines 2.83 / 2.71 / 2.72, table cells 1.92 / 1.69 / 1.68, new writers' words 2.71 / 1.24 / 1.22, Hindi words 2.83 / 2.38 / 2.47, real photos 7.21 / 6.01 / 6.05. Not better: Hindi pages 4.19 / 4.19 / 4.18, English pages 2.83 / 2.90 / 2.91, clean Hindi words 3.83 / 4.09 / 4.13, printed Hindi words 0.55 / 0.77 / 0.74.

- Max now reads by itself, but is not better than Mini Pini yet.
- On 220 of its own training pictures per set the model still gets 1.3 to 3.8% of the letters wrong, close to the exams (English pages 2.6 on training, 2.9 on the exam). So it is not memorising; part of the rest is slips in the answers themselves (capitals, spaces, commas).
- Three readers judging each other's texts (`src/jury.py`): Hindi pages 3.80 to 3.68, English pages 2.16 to 2.04, quick English 9.09 to 8.57, but dates and real photos got worse than the best single reader. Too little for three times the work; not used.

### The page exams have wrong answers (found at step 8,000)
The page lines were barely improving, so 36 random lines of each page exam were read by eye before looking at any answer. Letters that differ, in %:

| | model against exam answers | eye against exam answers | model against eye |
|---|---|---|---|
| English pages, before round 3 | 5.73 | 4.90 | 1.72 |
| English pages, Mini Pini step 8,000 | 5.73 | 4.90 | 1.61 |
| English pages, Max step 8,000 | 5.52 | 4.90 | 1.39 |
| Hindi pages, before round 3 | 3.40 | 3.29 | 3.98 |
| Hindi pages, Mini Pini step 8,000 | 2.83 | 3.29 | 3.19 |
| Hindi pages, Max step 8,000 | 2.61 | 3.29 | 3.41 |

- The writers were given a text and often wrote something a little different (left words out, small letters for capitals, other spelling). The answers hold the given text. On English pages most of the counted errors are the exam's own. The goals of 1.1 and 1.7 cannot be reached on these answers.
- In Hindi the model is closer to the answers than the eye reading was; that reading has its own mistakes, so it does not show how good the model really is.
- Small sample (36 lines each, one reader). To do: read more lines, repair the exams, and repair the same kind of answers in the training pages.
- English quick writing and bills from new suppliers are the real gaps.

### Why new suppliers' numbers stayed at 82% (step 8,000)
All 39 wrong numbers were looked at one by one. Few are misread digits: about 12 are dates whose slashes touch the digits or are read as 1, several are table lines read as a letter or digit, some are "/-" read as digits, and a few are the last zero lost where the ink runs into the border. Three or four are only a matter of spaces in the count.

The composed practice dates had wide gaps and random years since 1900. `TIGHT=1 src/bills.py` now makes squeezed ones: overlapping slashes, ink running into table lines, two to four cells in one picture, small and blurred pictures, recent years. 60,000 for training (2,756 writers' digits) and 500 for a new exam `hx_tight` (490 other writers). The step 8,000 model gets about 4 in 10 of these wrong, with the same kinds of mistakes. The kinds of mistakes come from looking at the exam bills, so those 11 bills are no longer a fully blind test for this one weakness; no picture or answer from them is used in training.

The run moved to an A100 at step 8,000 (about 2.6 to 4 times the L4's speed, 9.59 units per hour) and takes the new set in at step 12,000.

### A crash, and what changed because of it
The first A100 run stopped at its first test: the new machine lacked one package that only the scoring uses, and the state was saved after the test, not before. 4,000 steps (21 minutes, about 5.6 units with the idle time) were lost. Now the state is saved first and every 1,000 steps, a failing test cannot stop the training, and a new machine must pass one real scoring test before the run starts (`colab/takeover2.sh`).

### Work beside the run
- Arithmetic for printed forms (`prove()` in `src/handbill.py`, the same in `worker.js`): when quantity x rate = amount just fails in a row and exactly one small change makes it right (a "/-" read as 1, a letter for a zero, a zero lost at the border), that change is made. A single item under a printed heading is now also accepted. The same step 8,000 reader on the 20 locked bills: 66 to 71 of 76 rows, 14 to 17 whole bills. The 24 printed bills: unchanged (96.5% of cells, 24 of 24 shapes). Phone and desktop give the same answer on 4,250 tables and 300 readings. The rule came from looking at these bills' failures, so it needs new bills for an honest score.
- `TIGHT=1`: 160,000 squeezed dates, amounts and cells. `SHOP=1`: 60,000 shop lines from real people's digits and 8,000 pictures of shop words (3,989 real ones, the rest in 68 handwriting styles).
- The photo lines are judged again by the stronger reader (`src/rejudge.py`, `src/redlabel2.py`). On 240 exam lines with known answers the new rule keeps 67% at 2.6% wrong letters, where our own reading has 3.9%; the old rule kept 50% at 2.0%.
- Tried and dropped: erasing table lines before reading (cells a little better, plain numbers worse); reading each line up to nine times in slightly changed form and averaging (no gain on four exams).
- Checked and not used: 18 more collections on Hugging Face (other languages, computer-made, copies of IAM, or crossed-out words).

### Step 12,000 (first test on the A100) and more work beside the run
Best scores so far on almost every exam (Max, before round 3 / step 8,000 / step 12,000): dates 11.78 / 7.89 / 7.46, real photos 7.21 / 5.58 / 5.28, quick English 7.84 / 7.24 / 7.03, messy 5.17 / 5.24 / 4.96, bill lines 2.83 / 2.59 / 2.27, cells 1.92 / 1.51 / 1.28, numbers 1.70 / 1.34 / 1.03, Hindi words 2.83 / 2.14 / 1.90, Hindi pages 4.19 / 4.11 / 4.01, squeezed cells (new) 11.7 / 6.4.

- **Two readers for Max** (`Reader(partner=)`, `PARTNER` in `worker.js`): Fast reads the same line, and where the two differ both score every proposal (log probability over all letter positions, plus the word list). Weight .7, for lines with Hindi .25. In the real pipeline on 160 lines per exam: real photos 4.72 to 4.12, capitals 5.65 to 4.49, bill lines 2.37 to 1.93, messy 5.30 to 4.93, quick English 6.34 to 6.03, others unchanged within chance. Private bills, numbers right: 92 to 94% (known suppliers), 85 to 86% (new). Costs 4 MB. Simply averaging the two moment by moment is worse, because they place letters at slightly different times.
- Older versions of the big reader are worse partners than Fast. A stronger pull of the word list (.35, .5) makes things worse.
- **Capitals**: on quick English, lines in all capitals had 19.7% wrong letters, ordinary lines 6.6%. NIST SD19 sorted by writer gives real letters of 2,882 people (before: 232 with enough letters). The pictures have no labels, but everybody wrote each letter once, so the reader's odds plus a one-to-one match label them (`src/sd19.py`, 108,834 of 133,313 letters kept). `CAPS=1 src/bills.py`: 89,596 lines, new exam `hx_caps` with other writers. The general bill lines were made again with these letters (90,000).
- Many of the largest "errors" on quick English are the exam's own (two lines swapped, sideways words, wrong spelling), as on the page exams.

### The phone version, four times quicker
On a hard photo (patterned background, 128 found pieces over two passes) Max took 26.8 s on one slow server core, now 7.1 s; Mini Pini 16.7 to 5.7 s.
- **Fast reads everything first.** Pieces it is at least 95% sure about in every word are final; only the others go to the bigger reader (`src/cascade.py`: no loss at .95 on eight exams, 30 to 45% of printed words and bill lines skip the big reader, almost none of the messy ones).
- The check for a pattern in the background, the tilt and "which way is up" now use Fast only, before any slow reading. Pattern pieces are never sent to the big reader.
- A second worker reads on another core (no special browser permission needed). It receives the weights from the first one, so nothing is downloaded twice. The first worker must pause between pieces, or it never hears the answers.
- 24 printed bills on the phone version with Max: shape, total, GSTIN, date, shop, phone 24/24, cells 97.1%.

### Whole photos: new exam, what is really lost, and safer tables
- **`src/whole.py`**: 40 whole photos of the GNHK test part (2,817 words), counted in any order. Fast 79.1% of words right, Mini Pini at step 20,000 with Fast 83.8%. The tiny line finder covers 99.6% of the words, and reading perfectly cut lines gives the same 83.6%, so a bigger line finder (tested, +.8) is not worth 8 MB. What remains is reading.
- **Faint writing** (`ink()`): some faint pencil lines were read as a single dot. When the ink is less than 80 grey steps darker than the paper, the strip is darkened first. Date exam 6.74 to 6.14, others unchanged. The training now also contains faint lines treated the same way.
- **Bills photographed carelessly**: `WARP=n private/tools/rows.py` tilts (up to 7 degrees), turns the camera and bends the sheet. With Fast alone, rows right 160 to 169 of 178, whole bills 39 to 44 of 50, after three fixes: a printed heading with no numbers under it no longer blocks the bill reader; a single item numbered "1)" that multiplies out exactly is accepted; a stray mark after the amount is ignored. A table may also bridge up to four short rows. No bill was invented on 120 ordinary pages.
- **A mistake in the mix, found at step 24,000**: 390,000 new lines (squeezed dates, shop lines, capitals) had been filed as kind "date", which left the 36,000 real date lines 1% of the training instead of 15%. The date exam rose from 7.5 to 8.5. They now have shares of their own.

### Shrinking without loss (all int8 files so far had cost accuracy)
The int8 files used until now (static quantisation of weights and activations) made clearly more mistakes than the full model: on 400 lines each, bill 1.78 to 2.01, messy 4.51 to 4.66, Hindi pages 3.50 to 3.69, dates 6.21 to 6.75. `src/shrink.py` keeps every weight as an 8-bit number with one 16-bit scale for every 32 neighbours, small layers in 16 bit, and turns them back into full precision when the model loads (plain ONNX nodes that every runtime folds at load time).
| | size | bill | messy | Hindi pages | dates |
|---|---|---|---|---|---|
| Max, full precision | 96.6 MB | 1.78 | 4.51 | 3.50 | 6.21 |
| Max, new way | 26.2 MB | 1.78 | 4.47 | 3.52 | 6.21 |
| Max, old int8 | 25.5 MB | 2.01 | 4.66 | 3.69 | 6.75 |
| Fast, full precision | 12.2 MB | 3.19 | 5.62 | 4.04 | 9.94 |
| Fast, new way | 3.4 MB | 3.16 | 5.61 | 4.04 | 9.98 |
| Fast, old int8 | 4.1 MB | 3.31 | 5.47 | 4.07 | 10.70 |

It is a little slower in the browser (Mini Pini 5.9 to 8.4 s on a 50-piece bill on a slow server core).

**Doubtful words**: the app marked words whose weakest letter was under 45%, which caught 12% of the wrong words. Now also words where the two readers differ, or that no word list knows, when read under 80%: 8% of the words are marked, about half of the marks are right, and they catch 48% of the mistakes on bill lines.

### The bill's own sums choose the tilt
Short bills have too few pieces for the page straightening, so words of a slanted photo could fall into the wrong row. Now, when the sums do not work out, eight small leans are tried and the one that proves more rows is kept (never one that loses rows). Also a 1 that was read as a slash between quantity and rate is recognised when the product proves it. With Fast alone on four careless-photo variants: 170, 169, 165, 166 to 172, 174, 169, 172 of 178 rows. Through the real phone version with Mini Pini (step 20,000), 20 bills never used in training: 70 of 76 rows, 16 of 20 bills completely right (some rules were designed after looking at failures on these bills, so expect a little less on new ones). Phone and desktop logic agree on 306 of 306 saved readings. No bill was invented on 120 ordinary pages.

Tried and dropped tonight: letting Max read hard lines again at other widths (worse on four of five exams), a bigger line finder, more padding around lines.

### Nearest real words
I read 36 random quick-English lines of the public exam blind: 1.8% of my letters differ from its answers, Max (step 28,000) 3.2%, the app's old Max 5.1%, the first release 5.2%. So there was room, and many of the errors were not words at all ("scheel", "coeate"). `mend()`: a word that no list knows and that was read under 98% is compared with the 100,000-word list; the nearest words (one letter away, two from six letters on) are proposed, and the readers' own odds plus how common the word is decide. Letters wrong on 300 lines each, before and after: quick English 6.33 to 5.79, messy 4.18 to 3.89, real photos 4.03 to 3.56, English pages 2.39 to 2.20, Hindi pages 3.55 to 3.35, clean Hindi words 3.67 to 3.34, bill lines 1.93 to 1.86, printed words unchanged. 2 ms per line on the phone version.
Fast alone may now finish a line only when it is sure *and* every word is a known one.
`web/sameread.py`: phone and desktop give the same text for 238 of 239 lines from the same odds. Splitting and joining words was tried and changed nothing.
A digit in the middle of a word ("sch6me", some people write e like a 6) no longer counts as a normal word, so the nearest real word is proposed. A dictionary of 125,000 instead of 100,000 words changed nothing. Whole photos (`src/whole.py`, 40 photos): first release 84.0% of the words right, now 85.9%; what it writes 79.7 to 83.7% right.

**Memory**: Max with two big readers needs 1,035 MB, too much for some phones. On phones only the small reader is doubled: Fast 500, Mini Pini 620, Max 700 MB (the app before tonight: 355 to 430 MB with one reader and no partner). Photos turned by 90, 180 or 270 degrees give nearly the same text as upright ones (12 photos).

### End of the main run, and a second big reader
Version 2's main run ended at step 40,056. From step 28,000 on the scores only wobbled, so more of the same would have been wasted. The average of three moments (steps 20,000, 28,000, 40,056; `src/soup.py`) makes about 2% fewer mistakes than any single one and becomes the new Mini Pini.
Max's extra depth never made it better than Mini Pini. Replacement: a second big reader trained on lines stretched 1.5 times (`WIDE=1.5`), which sees more columns of squeezed writing. Max is then Mini Pini + Fast + the stretched reader, and all three judge every proposal. In the browser each big reader works on its own core; if the page ever dies while reading, the next visit uses one worker only.

### Version 2 finished: Mini Pini and Fast
Fast was trained for 75 minutes from the finished Max's soft answers, then blended with 20% of its old weights (`runs/s5`: quick English 7.46 to 6.55, clean Hindi words 4.85 to 4.42, at a small cost on squeezed cells). The same blend makes Mini Pini worse, so it stays as it is. Letters wrong (%), up to 600 lines per exam, each version through its own complete reader, on the exact files of the app:

| exam | first release (17 MB) | app before (31 MB Max) | new Fast (3.4 MB) | new Mini Pini (17 + 3.4 MB) |
|---|---|---|---|---|
| Hindi pages | 8.56 | 3.98 | 3.63 | 3.32 |
| English pages | 5.17 | 2.69 | 2.66 | 2.28 |
| clean Hindi words | 3.43 | 3.62 | 3.89 | 2.75 |
| wild Hindi words | 5.90 | 7.70 | 6.30 | 4.90 |
| quick English | 6.90 | 7.26 | 7.11 | 6.08 |
| messy lines | 6.52 | 5.25 | 5.33 | 4.70 |
| real photos | 6.74 | 6.86 | 4.72 | 3.13 |
| new Hindi words | 4.41 | 2.68 | 2.01 | 0.92 |
| new English words | 6.20 | 1.66 | 1.58 | 1.30 |
| dates | 20.46 | 11.81 | 7.93 | 6.11 |
| numbers | 4.86 | 1.83 | 1.48 | 1.06 |
| bill lines | 7.55 | 2.85 | 2.27 | 1.74 |
| bill cells | 11.18 | 2.12 | 1.70 | 1.29 |
| squeezed cells | 31.07 | 13.85 | 7.08 | 4.75 |
| capitals | 6.70 | 5.97 | 2.86 | 2.13 |
| printed Hindi words | 0.32 | 0.46 | 0.83 | 0.51 |
| average of 18 | 7.64 | 4.60 | 3.46 | 2.64 |

Settings (blend, word repair, partner weight) were chosen on 300 lines of ten of these exams, so a small part of the gain there is tuning.

### No Max any more, and the end of round 3
A second big reader on stretched lines (54 of 75 planned minutes, then stopped) made Max better on squeezed cells (4.75 to 4.19), bill lines (1.74 to 1.64) and cells, worse on real photos and dates: 2.64% on average against 2.64% for Mini Pini, for 17 MB more and more than twice the time. So Max was dropped, and the app has two readers: Fast (3.4 MB) and Mini Pini (17 MB plus Fast). Averaging the two big readers into one was neutral as well. With this data and this size the limit is reached; the next gain has to come from new real handwriting.
- Printed bills on the phone version with Mini Pini: 98.1% of the cells, shape, total, GSTIN, date, shop and phone 24/24.
- The second worker only gets work after it has answered: tested silent, forbidden, missing and low-memory, same text each time.
- Highlighted words: Mini Pini marks 6% of the words and catches 30 to 40% of its mistakes; Fast alone uses a stricter rule (about 60% of its marks are right).
- Colab units: 133.8 at the start of version 2, 9.96 left.

## Before the next round: what would help (research only, nothing trained)
Letters wrong (%), Mini Pini alone, 100 random lines each, own training lines / new people: quick English 2.4 / 7.1, English pages 1.0 / 2.4, Hindi pages 1.4 / 3.5, messy 0.4 / 4.6, numbers 0.2 / 1.2, bill lines 0.9 / 1.5, clean Hindi words 0.5 / 3.4. So it needs more writers, not more size.
- Literature: more capacity does not help on unfamiliar handwriting (arXiv 2411.17332); fine-tuning on a new writer cuts mistakes by 25% with 16 lines and 50% with 256 (arXiv 2302.06308); generated handwriting helps mainly when there is almost no real data (arXiv 2508.09936).
- New source: scanned office documents (`pixparse/idl-wds`, about 19 million pages, with text and confidence from a commercial reader). In 432 documents, 199 had an unsure line of several words; of 84 such lines looked at, about 19 were handwriting, nearly all by different people. That is at least 1 document in 10. English only.
- Looked at and not used: 25 other handwriting sets (Spanish, other languages, copies of IAM, computer-made, prescriptions).

### Tables only where there is a table
The scanner called anything a table when two rows had three pieces that roughly lined up, so drawings, formulas and widely spaced sentences on ordinary notes became tables. `regular()` (also in `worker.js`): column headings or amounts prove a table; otherwise at least three rows whose cells really stand in line (80%) and are filled (half). Tuned on 294 pages, checked on 160 other pages of notes and photos: pages with an invented table about 44 to 14, pages with a real table that still get one about 13 of 18 (judged by eye). All 24 printed bills and the 25 unseen invoices keep theirs, and the private bills are unchanged.

### Sonnet 5.6 as a labeller (blind, 380 exam lines)
Letters wrong without punctuation and capitals, Sonnet / Mini Pini: all English 1.4 / 2.6, quick English 2.0 / 4.1, dates 1.8 / 5.9, messy 2.1 / 3.4, English pages 0.9 / 0.7, all Hindi 5.2 / 4.3, Hindi pages 5.7 / 4.6, single Hindi words 2.6 / 1.1. On the 297 lines where both agree only 0.84% of the letters are wrong; where they differ Sonnet is closer 41 times and Mini Pini 32 times. So: a better teacher for English, only a second opinion for Hindi. Small sample, and Mini Pini has trained on other pages of the Hindi collections.

### Correction: Sonnet is better in Hindi too, or at least not worse
The Hindi result above was measured against answer sheets that are sometimes wrong, and the owner doubted it. So 40 new random lines were judged by eye against the ink (capitals, spaces and punctuation ignored). Lines without a mistake, Sonnet / Mini Pini: English 18 / 13 of 20, Hindi 19 / 16 of 20. All 31 Hindi lines of the big test where the two differ were also judged by eye with the names hidden (some had been seen before, so not fully blind): Sonnet better 12, Mini Pini 9, too close 10. So Sonnet is a usable teacher for both languages; the Hindi lead is small.

### A pack of 50,790 new lines for labelling
Two rounds: a strong reader labels everything, a stronger one corrects all unsure lines in bulk. The pack lives in a private repository of its own; `labels/` here holds the tool, the answers of the 700 hidden check lines and the page every line comes from.

| Part | Lines | Where from |
|---|---|---|
| English handwriting in office scans | 20,000 from 7,298 documents | `pixparse/idl-wds` (UCSF Industry Documents Library), `src/office.py` |
| English handwriting in phone photos, two readers disagree | 10,090 from 1,676 pages | `arnaudstiegler/reddit_handwriting` |
| Hindi words, our readers disagree | 20,000 | IIIT-INDIC-HW-WILD |
| Check lines with answers typed by people | 700 | GNHK, ICDAR 2024 |

`src/handprint.py` and `src/handprint2.py` tell handwriting from print (91% of the handwriting kept, 15% of the print let through, 95 lines marked by eye). Lines in other languages and pictures that stand in an exam are left out (`src/duetpack.py`).

Added while the labelling ran: 121 batches (12,147 lines), mainly what the first pack lacked, whole Hindi lines. 5,999 Hindi lines from 867 pages and 2,373 English lines from 407 pages (ICDAR 2024 test pages, which have no answers; only lines our own readers were not sure about, `src/pagecut.py`), 3,684 more office lines. Pack in total: 62,937 lines, 482 batches.

### The labels are back
61,281 lines were labelled (12 of 482 batches never came back). Hidden check lines marked "ok", wrong letters: photos 1.1%, Hindi words 2.3%, office 3.3%, Hindi lines 3.5% (many of the "mistakes" are misspellings of the writer that the official answer corrected). `src/duetbuild.py` keeps a line when it is marked ok (Hindi words also need a second reader), or marked unsure and another reader reads the same.

| Kind | Training lines | New test lines (pages never trained on) | Mini Pini today, wrong letters | Fast today |
|---|---|---|---|---|
| Office scans | 16,864 | 404 | 13.9% | 17.0% |
| Phone photos | 7,159 | 351 | 5.9% | 7.7% |
| Hindi words | 13,680 | 400 | 9.2% | 11.6% |
| Hindi lines | 5,413 | 303 | 3.8% | 3.9% |
| English lines | 2,344 | - | - | - |

These tests hold only hard lines (lines our readers were unsure about, except for the office scans), and their answers were written by the same labeller, so they show progress, not the everyday error rate. Next: training on Modal (`colab/modal_train.py`).
