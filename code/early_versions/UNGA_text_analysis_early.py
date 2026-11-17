# Early version of the UNGA analysis (first scripts written for the course)
#
# One script for both versions of the analysis:
#   - raw speeches (after preprocessing)
#   - speeches with the words of each session's official UN theme removed.
#     This is the robustness check: if results change once the theme words
#     are gone, part of what we saw was the UN agenda and not the countries.
#
# Set VERSION further down ("raw" or "no_theme") and run the script once
# for each. Word clouds are included.
#
# The revised, shorter analysis is ../02_unga_analysis_draft.py

import os
import re
import math
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from wordcloud import WordCloud

# 0. SETUP

# Run these ONCE, then comment them out
# nltk.download('punkt')
# nltk.download('punkt_tab')
# nltk.download('wordnet')
# nltk.download('omw-1.4')
# nltk.download('stopwords')

# paths are relative to this script
here = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(here, "..", "..", "data", "unga_speeches_with_themes.csv")

out_base      = os.path.join(here, "..", "..", "outputs", "early_version")
raw_dir       = os.path.join(out_base, "raw_speeches")
theme_adj_dir = os.path.join(out_base, "theme_adjusted_tables")
theme_rm_dir  = os.path.join(out_base, "theme_words_removed")

os.makedirs(raw_dir, exist_ok=True)
os.makedirs(theme_adj_dir, exist_ok=True)
os.makedirs(theme_rm_dir, exist_ok=True)

# 1. LOAD DATA

df = pd.read_csv(input_path, encoding="utf-8")

for col in ["speech_cleaned", "speech", "session", "country",
            "Official_language", "Coup_period", "session_theme"]:
    assert col in df.columns, f"{col} column not found"

# 2. PREPROCESSING: tokens_raw

english_stop = set(stopwords.words("english"))

# IMPORTANT: include both 'un' and 'must' explicitly here
custom_stop = {
    "page", "statement", "general", "assembly", "united", "nations",
    "nation", "mr", "president", "excellency", "excellencies",
    "session", "unga", "delegate", "delegation", "honourable",
    "honorable", "chairman", "chairperson",
    "gentleman", "lady", "ha", "u", "un", "must", "p", "e", "g",
    "buhari", "muhammadu", "rio", "one", "would"
}
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """
    Lowercase, tokenize, keep alphabetic, remove stopwords/protocol words,
    lemmatize. Returns list of tokens.
    """
    if pd.isna(text):
        return []

    text = str(text).lower()
    tokens = word_tokenize(text)

    cleaned = []
    for tok in tokens:
        # keep only pure alphabetic tokens (no digits, no punctuation)
        if not re.fullmatch(r"[a-z]+", tok):
            continue

        # remove stopwords/custom BEFORE lemmatization
        if tok in english_stop or tok in custom_stop:
            continue

        lemma = lemmatizer.lemmatize(tok)

        # remove stopwords/custom AFTER lemmatization too
        if lemma in english_stop or lemma in custom_stop:
            continue

        cleaned.append(lemma)

    return cleaned

# Recompute tokens_raw with updated stopword list
df["tokens_raw"] = df["speech_cleaned"].apply(preprocess_text)

# Save a copy with tokens_raw for later use
df_tokens_path = os.path.join(out_base, "unga_with_tokens_raw.csv")
df.to_csv(df_tokens_path, index=False, encoding="utf-8")


# Helper: generic function to compute top-10 tables
# given a particular token column and output folder
def compute_top10_tables(df_tokens, token_col, out_dir):
    """
    df_tokens: DataFrame containing at least
       ['session', 'country', 'Official_language', token_col]
    token_col: name of the column with token lists.
    out_dir : directory to save CSVs.

    Produces:
      - top10_words_by_session.csv
      - top10_words_by_country_session.csv
      - top10_words_by_language_session.csv
    """
    expl = df_tokens[["session", "country", "Official_language", token_col]].explode(token_col)
    expl = expl.dropna(subset=[token_col])
    expl = expl[expl[token_col] != ""].rename(columns={token_col: "token"})

    # --- Top 10 by session ---
    session_word_counts = (
        expl
        .groupby(["session", "token"])
        .size()
        .reset_index(name="count")
    )

    top10_by_session = (
        session_word_counts
        .sort_values(["session", "count"], ascending=[True, False])
        .groupby("session")
        .head(10)
    )

    top10_by_session_path = os.path.join(out_dir, "top10_words_by_session.csv")
    top10_by_session.to_csv(top10_by_session_path, index=False, encoding="utf-8")

    # --- Top 10 by country within each session ---
    cs_word_counts = (
        expl
        .groupby(["session", "country", "token"])
        .size()
        .reset_index(name="count")
    )

    top10_by_country_session = (
        cs_word_counts
        .sort_values(["session", "country", "count"],
                     ascending=[True, True, False])
        .groupby(["session", "country"])
        .head(10)
    )

    top10_by_country_session_path = os.path.join(out_dir, "top10_words_by_country_session.csv")
    top10_by_country_session.to_csv(top10_by_country_session_path, index=False, encoding="utf-8")

    # --- Top 10 by language within each session ---
    lang_word_counts = (
        expl
        .groupby(["session", "Official_language", "token"])
        .size()
        .reset_index(name="count")
    )

    top10_by_language_session = (
        lang_word_counts
        .sort_values(["session", "Official_language", "count"],
                     ascending=[True, True, False])
        .groupby(["session", "Official_language"])
        .head(10)
    )

    top10_by_language_session_path = os.path.join(out_dir, "top10_words_by_language_session.csv")
    top10_by_language_session.to_csv(top10_by_language_session_path, index=False, encoding="utf-8")

    print(f"Saved raw count tables to: {out_dir}")


# 3A. ANALYSIS 1: RAW SPEECHES

compute_top10_tables(df, "tokens_raw", raw_dir)


# 3B. ANALYSIS 2: THEME-ADJUSTED VECTORS
#     (deviation from session average)
def compute_theme_adjusted_tables(df_tokens, token_col, out_dir):
    """
    For each session & country, compute words over-used compared
    to session average: p_cs(w) - p_session(w), and take top 10.
    Also do the same for Official_language groups.
    """
    expl = df_tokens[["session", "country", "Official_language", token_col]].explode(token_col)
    expl = expl.dropna(subset=[token_col])
    expl = expl[expl[token_col] != ""].rename(columns={token_col: "token"})

    # --- Session-level frequencies ---
    session_totals = (
        expl.groupby("session")["token"]
        .count()
        .rename("session_total")
        .reset_index()
    )

    session_word_counts = (
        expl.groupby(["session", "token"])
        .size()
        .rename("session_count")
        .reset_index()
    )

    session_word_counts = session_word_counts.merge(session_totals, on="session", how="left")
    session_word_counts["p_session"] = session_word_counts["session_count"] / session_word_counts["session_total"]

    # --- Country-session level frequencies ---
    cs_totals = (
        expl.groupby(["session", "country"])["token"]
        .count()
        .rename("cs_total")
        .reset_index()
    )

    cs_word_counts = (
        expl.groupby(["session", "country", "token"])
        .size()
        .rename("cs_count")
        .reset_index()
    )

    cs_word_counts = cs_word_counts.merge(cs_totals, on=["session", "country"], how="left")
    cs_word_counts["p_cs"] = cs_word_counts["cs_count"] / cs_word_counts["cs_total"]

    # Add session average probabilities
    cs_word_counts = cs_word_counts.merge(
        session_word_counts[["session", "token", "p_session"]],
        on=["session", "token"],
        how="left"
    )

    cs_word_counts["deviation"] = cs_word_counts["p_cs"] - cs_word_counts["p_session"]

    # Top 10 words with largest positive deviation per (session, country)
    top10_dev_country = (
        cs_word_counts
        .sort_values(["session", "country", "deviation"],
                     ascending=[True, True, False])
        .groupby(["session", "country"])
        .head(10)
    )

    out_country_path = os.path.join(out_dir, "top10_theme_adj_words_by_country_session.csv")
    top10_dev_country.to_csv(out_country_path, index=False, encoding="utf-8")

    # --- Language-session level (EN vs FR) ---
    lang_totals = (
        expl.groupby(["session", "Official_language"])["token"]
        .count()
        .rename("lang_total")
        .reset_index()
    )

    lang_word_counts = (
        expl.groupby(["session", "Official_language", "token"])
        .size()
        .rename("lang_count")
        .reset_index()
    )

    lang_word_counts = lang_word_counts.merge(
        lang_totals, on=["session", "Official_language"], how="left"
    )
    lang_word_counts["p_lang"] = lang_word_counts["lang_count"] / lang_word_counts["lang_total"]

    lang_word_counts = lang_word_counts.merge(
        session_word_counts[["session", "token", "p_session"]],
        on=["session", "token"],
        how="left"
    )

    lang_word_counts["deviation"] = lang_word_counts["p_lang"] - lang_word_counts["p_session"]

    top10_dev_lang = (
        lang_word_counts
        .sort_values(["session", "Official_language", "deviation"],
                     ascending=[True, True, False])
        .groupby(["session", "Official_language"])
        .head(10)
    )

    out_lang_path = os.path.join(out_dir, "top10_theme_adj_words_by_language_session.csv")
    top10_dev_lang.to_csv(out_lang_path, index=False, encoding="utf-8")

    # For completeness, also save raw top 10 by session (same as in raw analysis)
    top10_by_session = (
        session_word_counts
        .sort_values(["session", "session_count"], ascending=[True, False])
        .groupby("session")
        .head(10)
    )
    out_session_path = os.path.join(out_dir, "top10_words_by_session_raw_counts.csv")
    top10_by_session.to_csv(out_session_path, index=False, encoding="utf-8")

    print(f"Saved theme-adjusted tables to: {out_dir}")

compute_theme_adjusted_tables(df, "tokens_raw", theme_adj_dir)


# 3C. ANALYSIS 3: THEME WORDS REMOVED

def preprocess_theme_text(text):
    """Get theme words per session, using same cleaning logic."""
    if pd.isna(text):
        return []
    text = str(text).lower()
    tokens = word_tokenize(text)
    out = []
    for tok in tokens:
        if not re.fullmatch(r"[a-z]+", tok):
            continue
        if tok in english_stop or tok in custom_stop:
            continue
        lemma = lemmatizer.lemmatize(tok)
        if lemma in english_stop or lemma in custom_stop:
            continue
        out.append(lemma)
    return out

# Build a dictionary: session -> set(theme_tokens)
theme_tokens = (
    df[["session", "session_theme"]]
    .drop_duplicates()
    .assign(theme_tokens=lambda d: d["session_theme"].apply(preprocess_theme_text))
)

theme_dict = {
    row["session"]: set(row["theme_tokens"])
    for _, row in theme_tokens.iterrows()
}

def remove_theme_tokens(row):
    sess = row["session"]
    toks = row["tokens_raw"]
    theme_set = theme_dict.get(sess, set())
    return [t for t in toks if t not in theme_set]

df["tokens_no_theme"] = df.apply(remove_theme_tokens, axis=1)

# Same top-10 tables but with theme words removed
compute_top10_tables(df, "tokens_no_theme", theme_rm_dir)

print("All RQ1 tables generated for: raw, theme-adjusted, and theme-removed.")


# CHOOSE THE VERSION
# "raw"      = speeches after preprocessing
# "no_theme" = same speeches, with each session's theme words removed
VERSION = "raw"

if VERSION == "raw":
    token_col = "tokens_raw"
    plot_dir = raw_dir
    tag = ""
    label = "raw speeches"
else:
    token_col = "tokens_no_theme"
    plot_dir = theme_rm_dir
    tag = "_themeadj"
    label = "theme words removed"

print("Running the", label, "version")


# WORD CLOUD
def make_wordcloud(tokens_series, out_path, title_text=None, max_words=200):
    all_text = " ".join(" ".join(t) for t in tokens_series if isinstance(t, list))
    wc = WordCloud(width=1600, height=900, background_color="white",
                   max_words=max_words).generate(all_text)
    plt.figure(figsize=(10, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    if title_text:
        plt.title(title_text)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved word cloud to:", out_path)

make_wordcloud(df[token_col],
               os.path.join(plot_dir, f"wordcloud{tag}.png"),
               title_text=f"Word cloud ({label})")


# 4. VISUALISATIONS (for the version chosen above)
# 4.1 Top 5 words for each session (one PNG per session, each with a different bar color)

top10_by_session_path = os.path.join(plot_dir, "top10_words_by_session.csv")
top10_sess = pd.read_csv(top10_by_session_path)

# Ensure sessions are sorted
sessions = sorted(top10_sess["session"].unique())

# Define a palette to cycle through for different sessions
session_colors = [
    "tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
    "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan"
]

for i, sess in enumerate(sessions):
    df_sess = (
        top10_sess[top10_sess["session"] == sess]
        .sort_values("count", ascending=False)
        .head(5)   # Top 5 for plotting
    )

    color = session_colors[i % len(session_colors)]

    plt.figure(figsize=(6, 4))
    plt.barh(df_sess["token"], df_sess["count"], color=color)
    plt.gca().invert_yaxis()
    plt.xlabel("Frequency")
    plt.title(f"Top 5 words - Session {sess} ({label})")
    plt.tight_layout()

    out_path = os.path.join(plot_dir, f"top5_words_session_{sess}{tag}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

print("Saved top 5 words per session plots in:", plot_dir)

# 4.2 Bar chart: total number of tokens by session (all speeches in that session)

session_token_counts = (
    df.groupby("session")[token_col]
      .apply(lambda col: sum(len(tokens) for tokens in col))
      .reset_index(name="total_tokens")
    .sort_values("session")
)

plt.figure(figsize=(7, 4))
plt.bar(session_token_counts["session"].astype(str), session_token_counts["total_tokens"])
plt.xlabel("Session")
plt.ylabel(f"Total number of tokens ({label})")
plt.title(f"Total token count by session ({label})")
plt.tight_layout()

session_bar_path = os.path.join(plot_dir, f"total_token_count_by_session{tag}.png")
plt.savefig(session_bar_path, dpi=300)
plt.close()

print("Saved total token count by session plot in:", plot_dir)

# 4.3 Bar chart: total number of tokens by country (across all sessions)

country_token_counts = (
    df.groupby("country")[token_col]
      .apply(lambda col: sum(len(tokens) for tokens in col))
      .reset_index(name="total_tokens")
    .sort_values("total_tokens", ascending=False)
)

plt.figure(figsize=(7, 5))
plt.barh(country_token_counts["country"], country_token_counts["total_tokens"])
plt.gca().invert_yaxis()
plt.xlabel(f"Total number of tokens ({label})")
plt.title(f"Total token count by country ({label})")
plt.tight_layout()

country_bar_path = os.path.join(plot_dir, f"total_token_count_by_country{tag}.png")
plt.savefig(country_bar_path, dpi=300)
plt.close()

print("Saved total token count by country plot in:", plot_dir)

# 4.4 Top 10 words for English-speaking and French-speaking countries (all sessions combined)

expl_lang = df[["Official_language", token_col]].explode(token_col)
expl_lang = expl_lang.dropna(subset=[token_col])
expl_lang = expl_lang[expl_lang[token_col] != ""].rename(columns={token_col: "token"})

def plot_top10_by_language(language_value, out_name):
    df_lang = expl_lang[expl_lang["Official_language"] == language_value].copy()
    if df_lang.empty:
        print(f"No data found for language={language_value}, skipping.")
        return

    lang_counts = (
        df_lang.groupby("token")
               .size()
               .reset_index(name="count")
               .sort_values("count", ascending=False)
               .head(10)
    )

    plt.figure(figsize=(6, 4))
    plt.barh(lang_counts["token"], lang_counts["count"])
    plt.gca().invert_yaxis()
    plt.xlabel("Frequency")
    plt.title(f"Top 10 words - {language_value} countries ({label})")
    plt.tight_layout()

    out_path = os.path.join(plot_dir, out_name)
    plt.savefig(out_path, dpi=300)
    plt.close()

# Adjust these to match the exact values in your Official_language column
plot_top10_by_language("English", f"top10_words_English_all_sessions{tag}.png")
plot_top10_by_language("French", f"top10_words_French_all_sessions{tag}.png")

print("Saved top 10 word plots for English and French speaking countries in:", plot_dir)


# 5. TOPIC MODELLING (LDA)

# 5.1 Prepare documents for LDA
df_lda = df.reset_index().rename(columns={"index": "doc_id"})
docs_tokens = df_lda[token_col].tolist()

# Use CountVectorizer with pre-tokenised input
vectorizer = CountVectorizer(
    tokenizer=lambda x: x,
    preprocessor=lambda x: x,
    token_pattern=None,
    min_df=2,
    max_df=0.9
)

X = vectorizer.fit_transform(docs_tokens)

# 5.2 Fit LDA with 7 topics
n_topics = 7
lda = LatentDirichletAllocation(
    n_components=n_topics,
    random_state=123,
    learning_method="batch"
)
lda.fit(X)

# Save topic model artefacts if useful later
topic_model_path = os.path.join(plot_dir, f"lda_7_topics_model{tag}.npz")
np.savez(
    topic_model_path,
    components=lda.components_,
    doc_topic=lda.transform(X)
)

# 5.3 Bar chart for each topic: top words, with different colours per topic
feature_names = vectorizer.get_feature_names_out()
n_top_words = 10

topic_colors = [
    "tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
    "tab:brown", "tab:pink"
]

for topic_idx, topic in enumerate(lda.components_):
    top_indices = topic.argsort()[::-1][:n_top_words]
    top_words = feature_names[top_indices]
    top_weights = topic[top_indices]

    color = topic_colors[topic_idx % len(topic_colors)]

    plt.figure(figsize=(7, 4))
    plt.barh(top_words[::-1], top_weights[::-1], color=color)
    plt.xlabel("Word importance (unnormalised)")
    plt.title(f"Topic {topic_idx + 1} - Top {n_top_words} words ({label})")
    plt.tight_layout()

    out_path = os.path.join(plot_dir, f"topic_{topic_idx + 1}_top_words{tag}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

print("Saved topic-word bar charts for 7 topics in:", plot_dir)

# 5.4 Build document–topic long table (gamma) for grouping plots
doc_topic_dist = lda.transform(X)

doc_topics_wide = pd.DataFrame(
    doc_topic_dist,
    columns=[f"topic_{k+1}" for k in range(n_topics)]
)
doc_topics_wide["doc_id"] = df_lda["doc_id"]

doc_topics_long = doc_topics_wide.melt(
    id_vars="doc_id",
    var_name="topic",
    value_name="gamma"
)

doc_topics_long["topic"] = doc_topics_long["topic"].str.replace("topic_", "", regex=False).astype(int)

meta = df_lda[["doc_id", "session", "country", "Official_language"]]
doc_topics_long = doc_topics_long.merge(meta, on="doc_id", how="left")

doc_topics_long_path = os.path.join(plot_dir, f"lda_doc_topics_long{tag}.csv")
doc_topics_long.to_csv(doc_topics_long_path, index=False, encoding="utf-8")
print("Saved LDA document-topic long table to:", doc_topics_long_path)


# 6. TOPIC PROPORTIONS BY SESSION, LANGUAGE, COUNTRY

def boxplots_by_group(doc_topics_long, group_var, out_name, selected_groups=None):
    """
    Boxplots of topic proportions (gamma) by topic, faceted by group_var
    - group_var: 'session', 'Official_language', or 'country'
    - selected_groups: optional subset to avoid huge grids
    """
    data = doc_topics_long.copy()

    if selected_groups is not None:
        data = data[data[group_var].isin(selected_groups)]

    groups = sorted(data[group_var].unique())
    if len(groups) == 0:
        print(f"No groups found for {group_var} with given filter, skipping {out_name}.")
        return

    n_groups = len(groups)
    ncols = min(4, n_groups)
    nrows = math.ceil(n_groups / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), sharey=True)
    if nrows * ncols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for ax, grp in zip(axes, groups):
        sub = data[data[group_var] == grp]
        topics_sorted = sorted(sub["topic"].unique())
        box_data = [sub[sub["topic"] == t]["gamma"].values for t in topics_sorted]

        ax.boxplot(box_data)
        ax.set_title(f"{group_var}: {grp}")
        ax.set_xlabel("Topic")
        ax.set_xticks(range(1, len(topics_sorted) + 1))
        ax.set_xticklabels(topics_sorted)
        ax.set_ylabel("Topic proportion (gamma)")

    for j in range(len(groups), len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(f"LDA topic proportions by {group_var} ({label})", y=1.02)
    plt.tight_layout()

    out_path = os.path.join(plot_dir, out_name)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved boxplot figure for {group_var} to:", out_path)


boxplots_by_group(
    doc_topics_long,
    group_var="session",
    out_name=f"lda_topics_by_session_boxplots{tag}.png",
    selected_groups=None
)

boxplots_by_group(
    doc_topics_long,
    group_var="Official_language",
    out_name=f"lda_topics_by_language_boxplots{tag}.png",
    selected_groups=None
)

boxplots_by_group(
    doc_topics_long,
    group_var="country",
    out_name=f"lda_topics_by_country_boxplots{tag}.png",
    selected_groups=None
)


# 7. RQ2 - SIMILARITIES & CLUSTERING (LDA TOPICS)

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist, squareform

# 7.1 COUNTRY-LEVEL TOPIC VECTORS (AVERAGE OVER SPEECHES)

# doc_topics_long has: doc_id, topic (1..7), gamma, session, country, Official_language

# Average topic proportions per country
country_topic = (
    doc_topics_long
    .groupby(["country", "topic"])["gamma"]
    .mean()
    .reset_index()
)

# Pivot to matrix: rows = countries, cols = topics
country_topic_matrix = (
    country_topic
    .pivot(index="country", columns="topic", values="gamma")
    .fillna(0)
)

country_names = list(country_topic_matrix.index)
topic_numbers = list(country_topic_matrix.columns)

# 7.2 COSINE SIMILARITY MATRIX BETWEEN COUNTRIES

# Each row is a country vector in topic space
country_vecs = country_topic_matrix.values  # shape: [n_countries, n_topics]

# Cosine similarity
sim_matrix = cosine_similarity(country_vecs, country_vecs)  # values in [0,1]

# 7.3 HEATMAP OF COUNTRY–COUNTRY SIMILARITY (UPPER TRIANGLE)

# Mask lower triangle to show only one side
mask_lower = np.tril(np.ones_like(sim_matrix, dtype=bool), k=-1)
sim_masked = np.ma.array(sim_matrix, mask=mask_lower)

# Use reversed viridis so higher similarity is darker
cmap = plt.cm.viridis_r
cmap.set_bad(color="white")  # masked (lower triangle) will be white

plt.figure(figsize=(8, 6))
im = plt.imshow(sim_masked, cmap=cmap, vmin=0, vmax=1)
plt.colorbar(im, label="Cosine similarity")

plt.xticks(range(len(country_names)), country_names, rotation=90)
plt.yticks(range(len(country_names)), country_names)
plt.title("Country–country similarity (LDA topics, upper triangle)")
plt.tight_layout()

heatmap_path = os.path.join(plot_dir, f"country_similarity_heatmap{tag}.png")
plt.savefig(heatmap_path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved country similarity heatmap to:", heatmap_path)

# 7.4 HIERARCHICAL CLUSTERING – DENDROGRAM (COUNTRIES)

# Use cosine distance for clustering
dist_condensed = pdist(country_vecs, metric="cosine")

# Linkage (average)
Z = linkage(dist_condensed, method="average")

plt.figure(figsize=(8, 5))
dendrogram(
    Z,
    labels=country_names,
    orientation="right",
    leaf_font_size=8,
)
plt.title("Hierarchical clustering of countries (cosine distance, LDA topics)")
plt.xlabel("Distance")
plt.ylabel("Country")
plt.tight_layout()

dendro_path = os.path.join(plot_dir, f"country_dendrogram{tag}.png")
plt.savefig(dendro_path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved country dendrogram to:", dendro_path)

# 7.5 2D CLUSTERING PLOT (PCA) – HOW CLOSE/FAR COUNTRIES ARE

# Map each country to its main official language (for colour)
country_lang = (
    df[["country", "Official_language"]]
    .drop_duplicates()
    .set_index("country")["Official_language"]
)

# Align language series to the order of country_names
country_lang_ordered = country_lang.reindex(country_names)
lang_unique = country_lang_ordered.dropna().unique()

# Assign colours by language
lang_color_map = {}
palette = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
for i, lang in enumerate(lang_unique):
    lang_color_map[lang] = palette[i % len(palette)]

# Default colour if language missing/other
default_color = "tab:gray"

colors = [
    lang_color_map.get(country_lang_ordered.loc[country], default_color)
    for country in country_names
]

# PCA to 2D
pca = PCA(n_components=2, random_state=123)
coords_2d = pca.fit_transform(country_vecs)

plt.figure(figsize=(7, 5))
plt.scatter(coords_2d[:, 0], coords_2d[:, 1], c=colors, s=60, edgecolor="k")

# Add country labels
for (x, y, name) in zip(coords_2d[:, 0], coords_2d[:, 1], country_names):
    plt.text(x, y, name, fontsize=8, ha="center", va="center")

plt.xlabel("PC1 (topic-space)")
plt.ylabel("PC2 (topic-space)")
plt.title(f"Country clustering in topic space (LDA, {label})")

# Build legend for languages
handles = []
for lang, col in lang_color_map.items():
    handles.append(
        plt.Line2D([0], [0], marker="o", color="w", label=lang,
                   markerfacecolor=col, markersize=8, markeredgecolor="k")
    )
if handles:
    plt.legend(handles=handles, title="Official language", loc="best")

plt.tight_layout()

pca_path = os.path.join(plot_dir, f"country_topicspace_pca{tag}.png")
plt.savefig(pca_path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved 2D PCA clustering plot to:", pca_path)

# 8. RQ3 - COUPS AND CHANGES IN SPEECH CONTENT

from sklearn.metrics.pairwise import cosine_similarity

coup_countries = ["Mali", "Guinea", "Burkina Faso"]

# 8.1 BAR CHARTS: WHICH SPEECHES ARE PRE/POST COUP?
#     (COUNTS BY SESSION AND Coup_period)
df["session"] = df["session"].astype(int)

for country in coup_countries:
    df_c = df[df["country"] == country].copy()
    if df_c.empty:
        print(f"No speeches found for {country}, skipping coup timing plot.")
        continue

    counts = (
        df_c.groupby(["session", "Coup_period"])
            .size()
            .reset_index(name="n_speeches")
    )

    counts_pivot = counts.pivot(index="session", columns="Coup_period", values="n_speeches").fillna(0)
    counts_pivot = counts_pivot.sort_index()

    sessions = counts_pivot.index.astype(str)
    pre_vals  = counts_pivot.get("No", 0).values
    post_vals = counts_pivot.get("Yes", 0).values

    x = np.arange(len(sessions))
    width = 0.35

    plt.figure(figsize=(7, 4))
    plt.bar(x - width/2, pre_vals,  width=width, label="Pre-coup (No)",  color="tab:blue")
    plt.bar(x + width/2, post_vals, width=width, label="Post-coup (Yes)", color="tab:red")

    plt.xticks(x, sessions, rotation=45)
    plt.ylabel("Number of speeches")
    plt.xlabel("Session")
    plt.title(f"{country}: number of speeches pre vs post coup")
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(plot_dir, f"{country.replace(' ', '_')}_coup_speech_counts_by_session{tag}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved coup timing bar chart for", country, "to:", out_path)

# 8.2 TOPIC SHIFTS PRE VS POST (PER COUNTRY)

# Ensure doc_topics_long has doc_id and Coup_period
if "doc_id" not in doc_topics_long.columns:
    df_lda_tmp = df.reset_index().rename(columns={"index": "doc_id"})
    doc_topics_long["doc_id"] = df_lda_tmp["doc_id"]

if "Coup_period" not in doc_topics_long.columns:
    df_lda_meta = df.reset_index().rename(columns={"index": "doc_id"})
    meta_coup = df_lda_meta[["doc_id", "Coup_period"]]
    doc_topics_long = doc_topics_long.merge(meta_coup, on="doc_id", how="left")

coup_topics = doc_topics_long[
    (doc_topics_long["country"].isin(coup_countries)) &
    (doc_topics_long["Coup_period"].isin(["Yes", "No"]))
].copy()

mean_topics = (
    coup_topics
    .groupby(["country", "Coup_period", "topic"])["gamma"]
    .mean()
    .reset_index()
)

# Pre vs post topic proportions
for country in coup_countries:
    sub = mean_topics[mean_topics["country"] == country].copy()
    if sub.empty:
        print(f"No topic data for {country}, skipping pre/post topic plot.")
        continue

    pivot = sub.pivot(index="topic", columns="Coup_period", values="gamma").fillna(0)
    pivot = pivot.sort_index()

    topics = pivot.index.astype(int)
    pre = pivot.get("No", 0).values
    post = pivot.get("Yes", 0).values

    x = np.arange(len(topics))
    width = 0.35

    plt.figure(figsize=(7, 4))
    plt.bar(x - width/2, pre,  width=width, label="Pre-coup (No)",  color="tab:blue")
    plt.bar(x + width/2, post, width=width, label="Post-coup (Yes)", color="tab:red")

    plt.xticks(x, topics)
    plt.xlabel("Topic")
    plt.ylabel("Mean topic proportion (γ)")
    plt.title(f"{country}: topic proportions pre vs post coup")
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(plot_dir, f"{country.replace(' ', '_')}_topics_pre_post{tag}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved pre/post topic proportion plot for", country, "to:", out_path)

# Topic change (post - pre)
for country in coup_countries:
    sub = mean_topics[mean_topics["country"] == country].copy()
    if sub.empty:
        continue

    pivot = sub.pivot(index="topic", columns="Coup_period", values="gamma").fillna(0)
    pivot = pivot.sort_index()

    diff = pivot.get("Yes", 0) - pivot.get("No", 0)

    topics = diff.index.astype(int)
    diff_values = diff.values

    plt.figure(figsize=(7, 4))
    colors_diff = ["tab:green" if d > 0 else "tab:orange" for d in diff_values]
    plt.bar(topics, diff_values, color=colors_diff)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("Topic")
    plt.ylabel("Change in mean topic proportion (post - pre)")
    plt.title(f"{country}: change in topic emphasis after coup")
    plt.tight_layout()

    out_path = os.path.join(plot_dir, f"{country.replace(' ', '_')}_topic_change_post_minus_pre{tag}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved topic change (post - pre) plot for", country, "to:", out_path)

# 8.3 SIMILARITY: PRE VS POST AND BETWEEN POST-COUP COUNTRIES

cp_matrix = (
    mean_topics
    .pivot_table(index=["country", "Coup_period"], columns="topic", values="gamma", fill_value=0)
)

cp_index = cp_matrix.index
cp_vecs = cp_matrix.values

# 8.3.1 Cosine distance pre vs post for each country
pre_post_rows = []
for country in coup_countries:
    if (country, "No") in cp_matrix.index and (country, "Yes") in cp_matrix.index:
        vec_pre = cp_matrix.loc[(country, "No")].values.reshape(1, -1)
        vec_post = cp_matrix.loc[(country, "Yes")].values.reshape(1, -1)
        sim = cosine_similarity(vec_pre, vec_post)[0, 0]
        dist = 1.0 - sim
        pre_post_rows.append({"country": country, "cosine_similarity": sim, "cosine_distance": dist})

pre_post_df = pd.DataFrame(pre_post_rows)

if not pre_post_df.empty:
    plt.figure(figsize=(6, 4))
    plt.bar(pre_post_df["country"], pre_post_df["cosine_distance"], color="tab:blue")
    plt.ylabel("Cosine distance (pre vs post)")
    plt.title("Change in topic profile after coup (per country)")
    plt.tight_layout()

    out_path = os.path.join(plot_dir, f"coup_pre_post_cosine_distance_by_country{tag}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved pre/post cosine distance bar chart to:", out_path)
else:
    print("No valid pre/post pairs for cosine distance computation.")

# 8.3.2 Distances between post-coup profiles across countries
post_vecs = {}
for country in coup_countries:
    key = (country, "Yes")
    if key in cp_matrix.index:
        post_vecs[country] = cp_matrix.loc[key].values.reshape(1, -1)

pairs = []
countries_post = list(post_vecs.keys())
for i in range(len(countries_post)):
    for j in range(i + 1, len(countries_post)):
        c1 = countries_post[i]
        c2 = countries_post[j]
        v1 = post_vecs[c1]
        v2 = post_vecs[c2]
        sim = cosine_similarity(v1, v2)[0, 0]
        dist = 1.0 - sim
        pairs.append({
            "pair": f"{c1}–{c2}",
            "cosine_similarity": sim,
            "cosine_distance": dist
        })

pairs_df = pd.DataFrame(pairs)

if not pairs_df.empty:
    plt.figure(figsize=(6, 4))
    plt.bar(pairs_df["pair"], pairs_df["cosine_distance"], color="tab:purple")
    plt.ylabel("Cosine distance")
    plt.title("Distances between post-coup topic profiles (Mali, Guinea, Burkina Faso)")
    plt.tight_layout()

    out_path = os.path.join(plot_dir, f"post_coup_between_countries_cosine_distance{tag}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved post-coup between-country cosine distance bar chart to:", out_path)
else:
    print("Not enough post-coup profiles to compute between-country distances.")

# EXTRA: SESSION-LEVEL CLUSTERING IN TOPIC SPACE

# 1. Build session-level topic vectors: mean gamma per session & topic
session_topic = (
    doc_topics_long
    .groupby(["session", "topic"])["gamma"]
    .mean()
    .reset_index()
)

session_topic_matrix = (
    session_topic
    .pivot(index="session", columns="topic", values="gamma")
    .fillna(0)
    .sort_index()
)

session_ids = list(session_topic_matrix.index)
session_vecs = session_topic_matrix.values

# A) Cosine similarity heatmap (sessions) – SAME STYLE AS COUNTRY

sim_sess = cosine_similarity(session_vecs, session_vecs)

mask_lower_sess = np.tril(np.ones_like(sim_sess, dtype=bool), k=-1)
sim_sess_masked = np.ma.array(sim_sess, mask=mask_lower_sess)

cmap = plt.cm.viridis_r
cmap.set_bad(color="white")

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(sim_sess_masked,
               cmap=cmap,
               vmin=0,
               vmax=1)
cbar = fig.colorbar(im, ax=ax, label="Cosine similarity")

labels = [str(s) for s in session_ids]
ax.set_xticks(range(len(session_ids)))
ax.set_xticklabels(labels, rotation=90)
ax.set_yticks(range(len(session_ids)))
ax.set_yticklabels(labels)
ax.set_title("Session–session similarity (LDA topics, upper triangle)")
fig.tight_layout()

sess_heatmap_path = os.path.join(plot_dir, f"session_similarity_heatmap{tag}.png")
fig.savefig(sess_heatmap_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved session similarity heatmap to:", sess_heatmap_path)

# B) Dendrogram of sessions (hierarchical clustering)

dist_sess = pdist(session_vecs, metric="cosine")
Z_sess = linkage(dist_sess, method="average")

fig, ax = plt.subplots(figsize=(8, 5))
dendrogram(
    Z_sess,
    labels=[str(s) for s in session_ids],
    orientation="right",
    leaf_font_size=8,
    ax=ax
)
ax.set_title("Hierarchical clustering of sessions (cosine distance, LDA topics)")
ax.set_xlabel("Distance")
ax.set_ylabel("Session")
fig.tight_layout()

sess_dendro_path = os.path.join(plot_dir, f"session_dendrogram{tag}.png")
fig.savefig(sess_dendro_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved session dendrogram to:", sess_dendro_path)

# C) 2D PCA plot: sessions in topic space (NO COLOUR GRADIENT)

pca_sess = PCA(n_components=2, random_state=123)
coords_sess = pca_sess.fit_transform(session_vecs)

fig, ax = plt.subplots(figsize=(7, 5))

# Single marker style, larger size
ax.scatter(coords_sess[:, 0], coords_sess[:, 1],
           s=120, facecolor="none", edgecolor="k")

# Larger labels for session numbers
for (x, y, s) in zip(coords_sess[:, 0], coords_sess[:, 1], session_ids):
    ax.text(x, y, str(s),
            fontsize=12,
            fontweight="bold",
            ha="center",
            va="center")

ax.set_xlabel("PC1 (topic-space)")
ax.set_ylabel("PC2 (topic-space)")
ax.set_title(f"Sessions in LDA topic space ({label})")
fig.tight_layout()

sess_pca_path = os.path.join(plot_dir, f"session_topicspace_pca{tag}.png")
fig.savefig(sess_pca_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved 2D PCA session clustering plot to:", sess_pca_path)
