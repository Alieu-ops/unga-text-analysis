# What do West African leaders talk about at the UN? (Draft analysis)

Text analysis of UN General Assembly speeches by seven West African countries,
sessions 67 to 80 (2012 to 2025).

Final project for *Text Analysis for Social Scientists*, MSc Data Science for
Public Policy and Management, KDI School. Individual project by Alieu Ceesay.

**Status: draft.** The code runs, but the analysis and the interpretation of
the results are still being revised.

## Questions

1. What topics do West African leaders talk about at the UN, and how do they
   change across sessions?
2. How similar are the countries' agendas?
3. Did the speeches of Mali, Guinea and Burkina Faso change after their coups?

## Data

- 82 speeches from Burkina Faso, The Gambia, Ghana, Guinea, Mali, Nigeria and
  Senegal, downloaded from the UN General Assembly website.
- Four countries speak in French (Burkina Faso, Guinea, Mali, Senegal). I
  translated their speeches into English with ChatGPT (version 5.1) so that all speeches
  could be analysed together.
- `data/speeches_docx/` has one Word file per speech.
- `data/unga_speeches_with_themes.csv` is the corpus used in the analysis. On
  top of the speech text it has the official theme of each UNGA session, the
  official language of the country, and whether the speech was given after a
  coup (`Coup_period`).

Note: the session 73 and 74 speeches were not available on the UN website for
most countries, so both sessions are left out of the analysis. The folder still
has a Gambia session 73 file (83 Word files in total), but it is not in the
analysis file.

## Code

Run the scripts from the `code/` folder.

| File | What it does |
|---|---|
| `01_build_corpus.py` | Reads the Word files and builds a CSV of speeches (country, session, text). |
| `02_unga_analysis_draft.py` | Revised main analysis: cleaning, LDA topic model, country similarity and the coup comparison. Saves figures and tables to `outputs/`. |
| `early_versions/UNGA_text_analysis_early.py` | The first version I wrote for the course. It is longer and also has word clouds, word-frequency charts and the robustness check (see below). |

### Early version and the robustness check

The early script can run the whole analysis on two versions of the speeches.
You choose with one setting at the top of the analysis part:

- `VERSION = "raw"` uses the speeches after preprocessing.
- `VERSION = "no_theme"` removes, from each speech, the words of that
  session's official UN theme (for example "development", "agenda" and
  "stage" in session 68, whose theme was "The Post-2015 Development Agenda:
  Setting the Stage").

Every UN session has an official theme, so all countries tend to use the same
words that year. The theme-removed version checks how much of what we see is
the UN's agenda and how much is the countries' own priorities. If the
grouping of countries changes once the theme words are gone, part of the
original result was driven by the theme.

It also saves tables of the words each country over-uses compared with the
session average ("theme-adjusted" tables).

Outputs of the early script go to `outputs/early_version/`.

## Report

`report/draft_report.pdf` is the draft write-up of the project: background,
research questions, methods, results and limitations.

## Methods

- Preprocessing in Python with NLTK: lowercasing, tokenising, removing
  stopwords (including UN words such as "assembly", "excellency" and
  "delegation"), and lemmatising.
- Topic model: Latent Dirichlet Allocation (LDA) with 7 topics, using
  scikit-learn.
- Country similarity: cosine similarity between the countries' average topic
  profiles, hierarchical clustering and PCA.
- Coup comparison: average topic shares before and after the coup for Mali,
  Guinea and Burkina Faso, and the cosine distance between the two profiles.

## Draft observations

- Several topics are dominated by country names (e.g. "mali", "burkina",
  "ghana"). This means some topics capture *who* is speaking more than *what*
  they talk about. Removing country names and demonyms is the next change I
  plan to make.
- When the official theme words were removed (early script, `no_theme`
  version), the grouping of the countries changed. Translation and preprocessing choices can change what a text
  measure seems to show, so I treat these results with care.

## What I learned

- Building and cleaning a text corpus from scratch.
- Topic modelling, cosine similarity, clustering and PCA on text data.
- That choices like translation, stopword lists and theme words affect the
  results, so a text measure needs checking before anyone relies on it.

## How to run

```
pip install -r requirements.txt
cd code
python 01_build_corpus.py
python 02_unga_analysis_draft.py
```

The first run of the analysis script downloads some NLTK data.
