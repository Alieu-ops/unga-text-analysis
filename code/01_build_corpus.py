# Step 1: build the speech corpus
#
# Reads every UNGA speech saved as a Word file in data/speeches_docx/
# and puts them into one CSV with four columns:
# document_name, country, session, speech.
#
# The file names tell us the country and the session, e.g.
# Gambia_67.docx -> Gambia, session 67
# Burkina_UNGA_80.docx -> Burkina Faso, session 80
#
# Note: the French speeches (Burkina Faso, Guinea, Mali, Senegal) were
# translated into English before being saved as Word files.

import os
import re
import pandas as pd
from docx import Document

# paths are relative to this script, so it runs on any computer
here = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(here, "..", "data", "speeches_docx")
OUTPUT_CSV = os.path.join(here, "..", "data", "unga_speeches_all_docx.csv")


def extract_text_from_docx(path):
    # keep only paragraphs that have text (skips logos, empty lines etc.)
    doc = Document(path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)


def extract_session_from_stem(stem):
    # the session is the number at the end of the file name
    m = re.search(r"(\d+)$", stem)
    return m.group(1) if m else None


def extract_country_from_stem(stem):
    # the country is the first part of the file name
    # (Burkina files are saved as "Burkina_..." so I map it to the full name)
    first_part = stem.split("_")[0]
    if first_part.lower() == "burkina":
        return "Burkina Faso"
    return first_part


rows = []

for fname in sorted(os.listdir(INPUT_DIR)):
    fpath = os.path.join(INPUT_DIR, fname)
    stem, ext = os.path.splitext(fname)

    if not os.path.isfile(fpath) or ext.lower() != ".docx":
        print(f"Skipping: {fname}")
        continue

    try:
        text = extract_text_from_docx(fpath)
        if not text:
            print(f"Warning - no text found in {fname}")

        rows.append({
            "document_name": fname,
            "country": extract_country_from_stem(stem),
            "session": extract_session_from_stem(stem),
            "speech": text,
        })
        print(f"{fname}: {len(text)} characters")

    except Exception as e:
        print(f"Could not read {fname}: {e}")


df = pd.DataFrame(rows, columns=["document_name", "country", "session", "speech"])
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

print(f"\nDone. Saved {len(df)} speeches to {OUTPUT_CSV}")
