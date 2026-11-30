# What do West African leaders talk about at the UN?

Text analysis of UN General Assembly General Debate speeches by seven West
African countries, sessions 67 to 80 (2012 to 2025).

Course project for *Text Analysis for Social Scientists*, MSc Data Science for
Public Policy and Management, KDI School (2025), revised in 2026.

The report is in [`report/UNGA_West_Africa_report.pdf`](report/UNGA_West_Africa_report.pdf).

## Questions

1. What topics do West African leaders talk about at the General Debate, and
   how do they change across sessions?
2. How similar are the agendas of English- and French-speaking countries, and
   which countries are closest to each other?
3. (a) Did the speeches of Mali, Guinea and Burkina Faso change after their
   coups, and by more than the speeches of countries without a coup?
   (b) Did the three coup countries become more similar to each other?

## Data

- 82 speeches from Burkina Faso, The Gambia, Ghana, Guinea, Mali, Nigeria and
  Senegal, downloaded from the UN General Assembly website.
- Four countries speak French (Burkina Faso, Guinea, Mali, Senegal). Their
  speeches were translated into English with ChatGPT (version 5.1) so that all
  speeches could be analysed together.
- `data/speeches_docx/` has one Word file per speech.
- `data/unga_speeches_with_themes.csv` is the corpus used in the analysis. On
  top of the speech text it has the official theme of each session, the
  official language of the country, and whether the speech was given after a
  coup (`Coup_period`).

Sessions 73 and 74 were not available on the UN website for most countries, so
both are left out. The Gambia (session 70) and Mali (session 75) are also
missing. The folder still has a Gambia session 73 file (83 Word files in
total), but it is not in the analysis file.

## Method

- Cleaning with NLTK: lowercasing, removing accents, stopwords and protocol
  words (such as "excellency" and "delegation"), and lemmatising. A repeated
  page header and scanning errors in one Nigerian speech (2017) are removed.
- Names of the seven countries, their people and capitals, and names of
  persons are removed, so that topics show what is said and not who says it.
- Each speech is split into chunks of 100 words. An LDA topic model with 7
  topics (scikit-learn) is fitted on the chunks and the topic shares are
  averaged back to each speech.
- The number of topics is checked with UMass coherence (4 to 10 topics), and
  the stability of the topics with five other random seeds.
- Country similarity: cosine similarity of the countries' average topic mix
  and hierarchical clustering.
- Coups: cosine distance between the topic mix before and after each coup,
  compared with countries without a coup (split at session 76), with exact
  permutation p-values. The distances between the coup countries are compared
  before and after the coups.
- Robustness: everything is rerun with names kept, and with each session's
  official theme words removed.

## Main results

- Development and climate is the largest topic (31 percent of the text),
  followed by Africa and UN reform (18 percent).
- The countries' agendas are similar and do not split by language. Ghana
  (Africa and UN reform) and Mali (Sahel security) are the outliers.
- Burkina Faso's speeches changed clearly after its coups, towards Sahel
  security and away from development. The changes in Mali and Guinea were
  close to those of countries without a coup.
- The coup countries did not become more similar to each other.
- With country names kept, the countries seem to split by language. This split
  came from the names, which is why they are removed.

## Files

| File | What it does |
|---|---|
| `code/01_build_corpus.py` | Reads the Word files and builds a CSV of speeches (country, session, text). |
| `code/02_unga_analysis.py` | Main analysis: cleaning, topic model, checks, country similarity, the coup comparison and the robustness checks. Saves figures to `outputs/figures/` and tables to `outputs/tables/`. |
| `code/early_versions/UNGA_text_analysis_early.py` | The first version written for the course (kept for reference). |
| `outputs/figures/` | Figures used in the report. |
| `outputs/tables/` | All results as CSV files, including `robustness_summary.csv`. |
| `report/UNGA_West_Africa_report.pdf` | The report. |

## How to run

```
pip install -r requirements.txt
cd code
python 01_build_corpus.py
python 02_unga_analysis.py
```

`01_build_corpus.py` rebuilds the raw speech file from the Word files. The
analysis itself reads `data/unga_speeches_with_themes.csv`, which adds the
session themes, languages and coup periods, so step 2 can be run on its own.

The first run downloads some NLTK data. The analysis takes about six minutes,
mostly for the topic-number and stability checks.
