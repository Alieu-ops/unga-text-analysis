# Step 2: topic analysis of West African UNGA speeches
#
# Research questions
#   RQ1 - What topics do West African leaders talk about at the UN General
#         Assembly, and how do they change across sessions?
#   RQ2 - How similar are the agendas of English- and French-speaking
#         countries, and which countries are closest to each other?
#   RQ3a - Did the speeches of Mali, Guinea and Burkina Faso change after
#          their coups, more than the speeches of countries without a coup?
#   RQ3b - Did the three coup countries become more similar to each other?
#
# Input:  data/unga_speeches_with_themes.csv (82 speeches, 7 countries,
#         sessions 67-80 without 73 and 74, French speeches translated)
# Output: figures in outputs/figures and tables in outputs/tables
#
# The whole analysis is run on three versions of the speeches:
#   "main"       country names, capitals and people's names removed
#   "names_kept" the same cleaning but names kept (the earlier approach)
#   "no_theme"   names removed and each session's official theme words removed
# The figures are for the main version. The other two versions are compared
# with it in outputs/tables/robustness_summary.csv.

import os
import re
import unicodedata
from itertools import combinations

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist
from scipy.optimize import linear_sum_assignment


# 1. Setup

# NLTK data (only downloads the first time)
for pkg in ["punkt", "punkt_tab", "wordnet", "omw-1.4", "stopwords"]:
    nltk.download(pkg, quiet=True)

# paths are relative to this script
here = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(here, "..", "data", "unga_speeches_with_themes.csv")
fig_dir = os.path.join(here, "..", "outputs", "figures")
tab_dir = os.path.join(here, "..", "outputs", "tables")
os.makedirs(fig_dir, exist_ok=True)
os.makedirs(tab_dir, exist_ok=True)

# model settings
N_TOPICS = 7          # number of LDA topics (checked in section 6)
SEED = 123            # random seed for the main model
N_TOP_WORDS = 10      # words used to describe each topic
COUP_COUNTRIES = ["Mali", "Guinea", "Burkina Faso"]
OTHER_COUNTRIES = ["Gambia", "Ghana", "Nigeria", "Senegal"]
BENCHMARK_SPLIT = 76  # for countries without a coup: sessions 76-80 vs earlier

# chart style (one blue for magnitude, blue and orange for before and after)
BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#b3b3b3"
TEXT = "#191919"
TEXT_2 = "#666666"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": TEXT_2,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def save_fig(fig, name):
    fig.savefig(os.path.join(fig_dir, name), facecolor="white")
    plt.close(fig)


def save_table(table, name, index=False):
    table.to_csv(os.path.join(tab_dir, name), index=index, encoding="utf-8")


# 2. Load the corpus

df = pd.read_csv(input_path, encoding="utf-8")
for col in ["speech_cleaned", "session", "country", "Official_language",
            "Coup_period", "session_theme"]:
    assert col in df.columns, f"{col} column not found"

df["session"] = pd.to_numeric(df["session"], errors="coerce")
df = df.dropna(subset=["session"]).reset_index(drop=True)
df["session"] = df["session"].astype(int)
df["post_coup"] = df["Coup_period"].eq("Yes")


# 3. Cleaning

english_stop = set(stopwords.words("english"))

# protocol words that appear in every speech, plus scanning errors
# (one Nigerian speech was scanned and "t" was often read as "f")
protocol_stop = {
    "page", "statement", "general", "assembly", "united", "nations", "nation",
    "mr", "mrs", "madam", "president", "excellency", "excellencies", "session",
    "unga", "delegate", "delegation", "honourable", "honorable", "chairman",
    "chairperson", "gentleman", "lady", "distinguished", "secretary", "dr",
    "ha", "u", "un", "must", "p", "e", "g", "one", "would", "also", "new",
    "york", "fax", "tel", "fhe", "af", "ofthe", "presidenf", "sfafemenf",
    "sepfember", "debafe", "unifed", "nafions", "hations", "excelyncy",
}

# names that tell us WHO is speaking rather than WHAT they talk about:
# the seven countries, their people and capitals, and names of persons
country_names = {
    "mali", "malian", "malians", "burkina", "faso", "burkinabe", "burkinabes",
    "guinea", "guinean", "guineans", "gambia", "gambian", "gambians",
    "ghana", "ghanaian", "ghanaians", "nigeria", "nigerian", "nigerians",
    "senegal", "senegalese",
    "bamako", "ouagadougou", "conakry", "banjul", "accra", "abuja", "dakar",
}
person_names = {
    "buhari", "muhammadu", "tinubu", "bola", "jonathan", "goodluck", "ebele",
    "shettima", "kashim", "osinbajo", "doumbouya", "mamadi", "conde", "alpha",
    "macky", "sall", "diomaye", "faye", "bassirou", "sonko", "amadou", "diagne",
    "assimi", "goita", "keita", "ibrahim", "boubacar", "maiga", "choguel",
    "kokalla", "abdoulaye", "diop", "modibo", "traore", "kabore", "roch",
    "damiba", "compaore", "blaise", "sankara", "thomas", "barrow", "adama",
    "jammeh", "yahya", "akufo", "addo", "nana", "dankwa", "mahama", "dramani",
    "john", "kwame", "nkrumah", "awoonor", "bassole", "yipene", "ouattara",
    "issoufou", "bazoum", "tiani", "abdourahamane", "guterres", "antonio",
    "annan", "kofi", "obama", "barack", "macron", "emmanuel", "gaulle",
    "merkel", "angela", "kutesa", "tijjani", "muhammad", "bande", "jeremic",
    "korosi", "lykketoft", "shahid", "abdulaziz", "dennis", "francis",
    "william", "kahamba", "mohamed", "ahmed",
}

lemmatizer = WordNetLemmatizer()

# the scanned Nigerian speech (2017) repeats a page header on every page
nigeria_header = re.compile(
    r"s[tf]a[tf]emen[tf] by presiden[tf] muhammadu buhari a[tf] [tf]he general "
    r"deba[tf]e o[f] [tf]he \S+ session of uni[tf]ed na[tf]ions general "
    r"assembly, \S+ sep[tf]ember 2017\.?")


def strip_accents(text):
    # "Burkinabè" -> "Burkinabe", so accented words are not lost
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def tokenize(text):
    """Lowercase, remove the page header, tokenize, keep alphabetic words,
    remove stopwords and protocol words, then lemmatize."""
    if pd.isna(text):
        return []
    text = strip_accents(str(text)).lower()
    text = nigeria_header.sub(" ", text)
    tokens = []
    for tok in word_tokenize(text):
        if not re.fullmatch(r"[a-z]+", tok):
            continue
        if tok in english_stop or tok in protocol_stop:
            continue
        lemma = lemmatizer.lemmatize(tok)
        if lemma in english_stop or lemma in protocol_stop:
            continue
        tokens.append(lemma)
    return tokens


def remove_words(tokens, words):
    return [t for t in tokens if t not in words]


df["tokens_names_kept"] = df["speech_cleaned"].apply(tokenize)
names = country_names | person_names
df["tokens_main"] = df["tokens_names_kept"].apply(lambda t: remove_words(t, names))

# theme words of each session, cleaned the same way
theme_words = {s: set(tokenize(th)) for s, th in
               df[["session", "session_theme"]].drop_duplicates().values}
df["tokens_no_theme"] = df.apply(
    lambda r: remove_words(r["tokens_main"], theme_words[r["session"]]), axis=1)

theme_table = pd.DataFrame(
    [{"session": s, "theme_words_removed": ", ".join(sorted(w))}
     for s, w in sorted(theme_words.items())])
save_table(theme_table, "theme_words_by_session.csv")

VERSIONS = {"main": "tokens_main",
            "names_kept": "tokens_names_kept",
            "no_theme": "tokens_no_theme"}


# 4. Corpus description

df["n_tokens"] = df["tokens_main"].apply(len)
corpus_summary = (df.groupby(["country", "Official_language"])
                    .agg(speeches=("session", "size"),
                         post_coup_speeches=("post_coup", "sum"),
                         mean_words_after_cleaning=("n_tokens", "mean"))
                    .round(0).reset_index())
save_table(corpus_summary, "corpus_summary.csv")


# 5. Topic model helpers

# A whole speech covers many subjects, and with only 82 long documents LDA
# put most of the text into one or two general topics. So each speech is cut
# into chunks of 100 cleaned words, the model is fitted on the chunks, and a
# speech's topic shares are the average over its chunks (weighted by length).
CHUNK = 100


def make_chunks(token_lists):
    chunks, speech_id = [], []
    for i, tokens in enumerate(token_lists):
        for start in range(0, len(tokens), CHUNK):
            piece = tokens[start:start + CHUNK]
            # a short last piece is added to the chunk before it
            if len(piece) < CHUNK // 2 and speech_id and speech_id[-1] == i:
                chunks[-1] = chunks[-1] + piece
            else:
                chunks.append(piece)
                speech_id.append(i)
    return chunks, np.array(speech_id)


def fit_lda(token_lists, k=N_TOPICS, seed=SEED):
    """Fit LDA on the chunks. Words are kept if they appear in at least 5
    chunks and in at most half of them (very common words say little about
    a topic). Returns the word list, the model, the topic shares of every
    speech, and the chunk-word count matrix."""
    chunks, speech_id = make_chunks(token_lists)
    vec = CountVectorizer(tokenizer=lambda x: x, preprocessor=lambda x: x,
                          token_pattern=None, lowercase=False,
                          min_df=5, max_df=0.5)
    X = vec.fit_transform(chunks)
    lda = LatentDirichletAllocation(n_components=k, random_state=seed,
                                    learning_method="batch", max_iter=100)
    chunk_topic = lda.fit_transform(X)
    lengths = np.array([len(c) for c in chunks])
    speech_topic = np.zeros((len(token_lists), k))
    for i in range(len(token_lists)):
        mask = speech_id == i
        speech_topic[i] = np.average(chunk_topic[mask], axis=0, weights=lengths[mask])
    return vec.get_feature_names_out(), lda, speech_topic, X


def top_words(lda, words, n=N_TOP_WORDS):
    return [[words[i] for i in comp.argsort()[::-1][:n]]
            for comp in lda.components_]


def umass_coherence(topics, X, words):
    """UMass coherence (Mimno et al., 2011): do a topic's top words appear
    in the same chunks? Closer to zero is better."""
    present = (X > 0).astype(int).tocsc()
    col = {w: i for i, w in enumerate(words)}
    scores = []
    for t in topics:
        idx = [col[w] for w in t]
        s = 0.0
        for m in range(1, len(idx)):
            for l in range(m):
                both = present[:, idx[m]].multiply(present[:, idx[l]]).sum()
                s += np.log((both + 1) / present[:, idx[l]].sum())
        scores.append(s)
    return float(np.mean(scores))


# 6. How many topics? Coherence for 4 to 10 topics (main version)

coh_rows = []
for k in range(4, 11):
    for seed in [1, 2, 3]:
        w, m, _, Xk = fit_lda(df["tokens_main"].tolist(), k=k, seed=seed)
        coh_rows.append({"n_topics": k, "seed": seed,
                         "umass": umass_coherence(top_words(m, w), Xk, w)})
coherence = (pd.DataFrame(coh_rows).groupby("n_topics")["umass"]
             .agg(["mean", "std"]).round(3).reset_index())
save_table(coherence, "topic_number_coherence.csv")

fig, ax = plt.subplots(figsize=(5, 2.8))
ax.errorbar(coherence["n_topics"], coherence["mean"], yerr=coherence["std"],
            color=BLUE, marker="o", markersize=6, linewidth=2, capsize=3)
ax.axvline(N_TOPICS, color=GREY, linestyle="--", linewidth=1)
ax.set_xlabel("Number of topics")
ax.set_ylabel("UMass coherence (higher is better)")
ax.grid(axis="y", color="#eeeeee")
save_fig(fig, "fig_a1_topic_number_coherence.png")


# 7. Main topic model

words, lda, doc_topic, X = fit_lda(df["tokens_main"].tolist())
topics_main = top_words(lda, words)
topic_ids = list(range(1, N_TOPICS + 1))
topic_cols = [f"topic_{k}" for k in topic_ids]

# short labels, given by reading each topic's top words and the speeches
# with the highest share of the topic (see rq1_top_speeches_by_topic.csv).
# They fit this model (seed 123) only and must be checked if anything changes.
TOPIC_LABELS = {
    1: "Africa and UN reform",
    2: "Peace processes, Middle East",
    3: "Sahel security, terrorism",
    4: "Multilateralism, shared future",
    5: "Ebola (mixed topic)",
    6: "Development and climate",
    7: "Opening courtesies",
}

topic_table = pd.DataFrame({
    "topic": topic_ids,
    "label": [TOPIC_LABELS[k] for k in topic_ids],
    "top_words": [", ".join(t) for t in topics_main],
    "mean_share": doc_topic.mean(axis=0).round(3),
})
save_table(topic_table, "rq1_topics.csv")

doc_topics = pd.DataFrame(doc_topic, columns=topic_cols)
doc_topics = pd.concat([df[["country", "session", "Official_language",
                            "Coup_period", "post_coup"]], doc_topics], axis=1)
save_table(doc_topics.round(4), "rq1_doc_topics.csv")

# the three speeches with the highest share of each topic (to read them)
top_docs = []
for k, c in zip(topic_ids, topic_cols):
    for _, r in doc_topics.nlargest(3, c).iterrows():
        top_docs.append({"topic": k, "country": r["country"],
                         "session": r["session"], "share": round(r[c], 3)})
save_table(pd.DataFrame(top_docs), "rq1_top_speeches_by_topic.csv")

# stability: refit with five other seeds and match each topic to the most
# similar topic of the new model (cosine similarity of the word weights)
def topic_word_dist(model):
    return model.components_ / model.components_.sum(axis=1, keepdims=True)

base = topic_word_dist(lda)
stab = []
for seed in [1, 2, 3, 4, 5]:
    _, m, _, _ = fit_lda(df["tokens_main"].tolist(), seed=seed)
    sim = cosine_similarity(base, topic_word_dist(m))
    rows, cols = linear_sum_assignment(-sim)
    for r, c in zip(rows, cols):
        stab.append({"seed": seed, "topic": r + 1, "similarity": sim[r, c]})
stability = (pd.DataFrame(stab).groupby("topic")["similarity"]
             .agg(["mean", "min"]).round(2).reset_index())
save_table(stability, "topic_stability_across_seeds.csv")


# 8. Corpus coverage figure

countries = sorted(df["country"].unique())
sessions = sorted(df["session"].unique())
fig, ax = plt.subplots(figsize=(7, 2.9))
for i, c in enumerate(countries):
    for j, s in enumerate(sessions):
        row = df[(df["country"] == c) & (df["session"] == s)]
        if row.empty:
            ax.text(j, i, "missing", ha="center", va="center",
                    fontsize=6, color=TEXT_2)
            continue
        colour = ORANGE if row["post_coup"].iloc[0] else "#cce3fd"
        ax.add_patch(plt.Rectangle((j - 0.45, i - 0.4), 0.9, 0.8,
                                   color=colour, linewidth=0))
ax.set_xlim(-0.5, len(sessions) - 0.5)
ax.set_ylim(len(countries) - 0.5, -0.5)
ax.set_xticks(range(len(sessions)))
ax.set_xticklabels([f"{s}\n{s + 1945}" for s in sessions])
ax.set_yticks(range(len(countries)))
ax.set_yticklabels(countries)
ax.tick_params(length=0)
for side in ["left", "bottom"]:
    ax.spines[side].set_visible(False)
ax.set_xlabel("UNGA session and year")
handles = [plt.Rectangle((0, 0), 1, 1, color="#cce3fd"),
           plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
ax.legend(handles, ["Speech", "Speech after a coup"], loc="upper center",
          bbox_to_anchor=(0.5, 1.2), ncol=2, frameon=False)
save_fig(fig, "fig1_corpus_coverage.png")


# 9. RQ1 figures

# 9.1 top words of each topic
fig, axes = plt.subplots(2, 4, figsize=(11, 5.2))
axes = axes.flatten()
for k in topic_ids:
    ax = axes[k - 1]
    comp = lda.components_[k - 1]
    idx = comp.argsort()[::-1][:N_TOP_WORDS]
    weights = comp[idx] / comp.sum()
    ax.barh(range(N_TOP_WORDS), weights[::-1], color=BLUE, height=0.7)
    ax.set_yticks(range(N_TOP_WORDS))
    ax.set_yticklabels(words[idx][::-1])
    ax.set_title(f"{k}. {TOPIC_LABELS[k]}", loc="left", fontsize=9)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
for j in range(N_TOPICS, len(axes)):
    axes[j].axis("off")
fig.supxlabel("Word probability within the topic", color=TEXT_2, fontsize=9)
fig.tight_layout()
save_fig(fig, "fig2_topic_top_words.png")


def heatmap(ax, matrix, row_labels, col_labels, vmax=None, vmin=0,
            fmt="{:.2f}"):
    """Annotated heatmap with one blue scale (darker = larger)."""
    vmax = vmax or matrix.max()
    ax.imshow(matrix, cmap=BLUES, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7,
                    color="white" if v > vmin + 0.6 * (vmax - vmin) else TEXT)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


labels_short = [f"{k}. {TOPIC_LABELS[k]}" for k in topic_ids]

# 9.2 topic shares by session
session_topics = doc_topics.groupby("session")[topic_cols].mean()
save_table(session_topics.round(3), "rq1_session_topic_shares.csv", index=True)
fig, ax = plt.subplots(figsize=(8, 3.4))
heatmap(ax, session_topics.T.values, labels_short,
        [str(s) for s in session_topics.index], vmax=0.6)
ax.set_xlabel("UNGA session")
save_fig(fig, "fig3_topics_by_session.png")

# 9.3 topic shares by country
country_topics = doc_topics.groupby("country")[topic_cols].mean()
save_table(country_topics.round(3), "rq1_country_topic_shares.csv", index=True)
fig, ax = plt.subplots(figsize=(7, 3.4))
heatmap(ax, country_topics.T.values, labels_short,
        list(country_topics.index), vmax=0.6)
ax.set_xticklabels(country_topics.index, rotation=30, ha="right")
save_fig(fig, "fig4_topics_by_country.png")


# 10. RQ2 - similarity of countries

lang = df.groupby("country")["Official_language"].first()


def country_similarity(doc_topic_df):
    """Average topic shares per country, cosine similarity between
    countries, the two-group clustering and the language comparison."""
    prof = doc_topic_df.groupby("country")[topic_cols].mean()
    sim = pd.DataFrame(cosine_similarity(prof.values),
                       index=prof.index, columns=prof.index)
    Z = linkage(pdist(prof.values, metric="cosine"), method="average")
    groups = fcluster(Z, 2, criterion="maxclust")
    clusters = {}
    for c, g in zip(prof.index, groups):
        clusters.setdefault(g, []).append(c)
    pairs = list(combinations(prof.index, 2))
    within_en = [sim.loc[a, b] for a, b in pairs
                 if lang[a] == lang[b] == "English"]
    within_fr = [sim.loc[a, b] for a, b in pairs
                 if lang[a] == lang[b] == "French"]
    between = [sim.loc[a, b] for a, b in pairs if lang[a] != lang[b]]
    summary = {"within_english": np.mean(within_en),
               "within_french": np.mean(within_fr),
               "between_languages": np.mean(between),
               "clusters": " | ".join(", ".join(sorted(v))
                                      for v in sorted(clusters.values()))}
    return sim, Z, summary


sim, Z, rq2_main = country_similarity(doc_topics)
save_table(sim.round(3), "rq2_country_similarity.csv", index=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6),
                               gridspec_kw={"width_ratios": [1.1, 1]})
d = dendrogram(Z, labels=list(sim.index), orientation="left", ax=ax1,
               color_threshold=0, above_threshold_color=BLUE,
               leaf_font_size=9)
ax1.set_xlabel("Cosine distance (0 = same topic mix)")
ax1.set_title("a. Clustering of countries", loc="left")
ax1.tick_params(axis="y", length=0)
ax1.spines["left"].set_visible(False)
order = d["ivl"][::-1]
heatmap(ax2, sim.loc[order, order].values, order, order, vmax=1, vmin=0.4)
ax2.set_xticklabels(order, rotation=45, ha="right")
ax2.set_title("b. Cosine similarity of topic mix", loc="left")
fig.tight_layout()
save_fig(fig, "fig5_country_similarity.png")


# 11. RQ3 - coups

def cos_dist(a, b):
    return 1 - cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0, 0]


def split_change(vectors, after):
    """Distance between the mean topic mix before and after a split, and an
    exact permutation p-value: the share of all ways of splitting the same
    speeches into groups of the same sizes that give a distance at least as
    large. A small value means the real split is unusual."""
    observed = cos_dist(vectors[~after].mean(0), vectors[after].mean(0))
    n, n_after = len(vectors), int(after.sum())
    count = total = 0
    for idx in combinations(range(n), n_after):
        mask = np.zeros(n, dtype=bool)
        mask[list(idx)] = True
        total += 1
        if cos_dist(vectors[~mask].mean(0), vectors[mask].mean(0)) >= observed - 1e-12:
            count += 1
    return observed, count / total, int((~after).sum()), n_after


def coup_analysis(doc_topic_df):
    rows = []
    for c in COUP_COUNTRIES + OTHER_COUNTRIES:
        sub = doc_topic_df[doc_topic_df["country"] == c].sort_values("session")
        vecs = sub[topic_cols].values
        if c in COUP_COUNTRIES:
            after = sub["post_coup"].values
            group = "Coup country (split at its coup)"
        else:
            after = (sub["session"] >= BENCHMARK_SPLIT).values
            group = f"No coup (split at session {BENCHMARK_SPLIT})"
        dist, p, n_pre, n_post = split_change(vecs, after)
        rows.append({"country": c, "group": group, "speeches_before": n_pre,
                     "speeches_after": n_post, "cosine_distance": dist,
                     "permutation_p": p})
    change = pd.DataFrame(rows)

    # RQ3b: distances between the coup countries before and after
    prof = {}
    for c in COUP_COUNTRIES:
        sub = doc_topic_df[doc_topic_df["country"] == c]
        prof[(c, "before")] = sub.loc[~sub["post_coup"], topic_cols].values.mean(0)
        prof[(c, "after")] = sub.loc[sub["post_coup"], topic_cols].values.mean(0)
    conv = []
    for a, b in combinations(COUP_COUNTRIES, 2):
        conv.append({"pair": f"{a} and {b}",
                     "distance_before": cos_dist(prof[(a, "before")], prof[(b, "before")]),
                     "distance_after": cos_dist(prof[(a, "after")], prof[(b, "after")])})
    return change, pd.DataFrame(conv), prof


change, convergence, coup_profiles = coup_analysis(doc_topics)
save_table(change.round(3), "rq3a_change_before_after.csv")
save_table(convergence.round(3), "rq3b_coup_country_distances.csv")

# 11.1 topic mix before and after each coup (dumbbell chart)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, c in zip(axes, COUP_COUNTRIES):
    before = coup_profiles[(c, "before")]
    after = coup_profiles[(c, "after")]
    y = np.arange(N_TOPICS)
    for yi, b, a in zip(y, before, after):
        ax.plot([b, a], [yi, yi], color="#dddddd", linewidth=2, zorder=1)
    ax.scatter(before, y, color=BLUE, s=40, zorder=2, label="Before the coup",
               edgecolor="white", linewidth=1)
    ax.scatter(after, y, color=ORANGE, s=40, zorder=3, label="After the coup",
               edgecolor="white", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels_short)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_title(c, loc="left")
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.set_xlabel("Mean topic share")
    ax.tick_params(axis="y", length=0)
handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="upper center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 1.06))
fig.tight_layout()
save_fig(fig, "fig6_coup_topics_before_after.png")

# 11.2 how much did the topic mix change? coup countries vs the others
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.2),
                               gridspec_kw={"width_ratios": [1.3, 1]})
ch = change.sort_values("cosine_distance")
colours = [ORANGE if c in COUP_COUNTRIES else GREY for c in ch["country"]]
ax1.barh(ch["country"], ch["cosine_distance"], color=colours, height=0.6)
for yi, (d_, p_) in enumerate(zip(ch["cosine_distance"], ch["permutation_p"])):
    p_text = "p < 0.01" if p_ < 0.01 else f"p = {p_:.2f}"
    ax1.text(d_ + 0.01, yi, f"{d_:.2f}  ({p_text})", va="center",
             fontsize=7, color=TEXT)
ax1.set_xlim(0, max(ch["cosine_distance"]) * 1.45)
ax1.set_xlabel("Cosine distance, before vs after")
ax1.set_title("a. Change in topic mix", loc="left")
ax1.tick_params(axis="y", length=0)
ax1.legend([plt.Rectangle((0, 0), 1, 1, color=ORANGE),
            plt.Rectangle((0, 0), 1, 1, color=GREY)],
           ["Coup (split at the coup)", f"No coup (split at session {BENCHMARK_SPLIT})"],
           loc="lower right", frameon=False, fontsize=7)

y = np.arange(len(convergence))
for yi, (b, a) in enumerate(zip(convergence["distance_before"],
                                convergence["distance_after"])):
    ax2.plot([b, a], [yi, yi], color="#dddddd", linewidth=2, zorder=1)
ax2.scatter(convergence["distance_before"], y, color=BLUE, s=45, zorder=2,
            label="Before the coups", edgecolor="white")
ax2.scatter(convergence["distance_after"], y, color=ORANGE, s=45, zorder=3,
            label="After the coups", edgecolor="white")
ax2.set_yticks(y)
ax2.set_yticklabels(convergence["pair"])
ax2.invert_yaxis()
ax2.set_xlim(left=0)
ax2.set_xlabel("Cosine distance between the two countries")
ax2.set_title("b. Distance between coup countries", loc="left")
ax2.legend(frameon=False, fontsize=7, loc="center right")
ax2.tick_params(axis="y", length=0)
for ax in (ax1, ax2):
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
fig.tight_layout()
save_fig(fig, "fig7_coup_change_and_convergence.png")


# 12. Robustness: run the same steps on the other two versions

def name_share(topics):
    """Share of the topics' top words that are country or person names."""
    flat = [w for t in topics for w in t]
    return np.mean([w in names for w in flat])


robust_rows = []
for version, col in VERSIONS.items():
    if version == "main":
        w_, m_, dt_ = words, lda, doc_topic
    else:
        w_, m_, dt_, _ = fit_lda(df[col].tolist())
        save_table(pd.DataFrame({"topic": topic_ids,
                                 "top_words": [", ".join(t) for t in top_words(m_, w_)]}),
                   f"robustness_topics_{version}.csv")
    dtd = pd.concat([df[["country", "session", "post_coup"]],
                     pd.DataFrame(dt_, columns=topic_cols)], axis=1)
    _, _, s2 = country_similarity(dtd)
    ch_, cv_, _ = coup_analysis(dtd)
    row = {"version": version,
           "share_of_top_words_that_are_names": name_share(top_words(m_, w_)),
           "two_country_groups": s2["clusters"],
           "similarity_within_english": s2["within_english"],
           "similarity_within_french": s2["within_french"],
           "similarity_between_languages": s2["between_languages"]}
    for _, r in ch_.iterrows():
        row[f"change_{r['country']}"] = r["cosine_distance"]
        row[f"p_{r['country']}"] = r["permutation_p"]
    for _, r in cv_.iterrows():
        row[f"before_{r['pair']}"] = r["distance_before"]
        row[f"after_{r['pair']}"] = r["distance_after"]
    robust_rows.append(row)

robustness = pd.DataFrame(robust_rows).round(3).set_index("version").T
save_table(robustness, "robustness_summary.csv", index=True)

print(topic_table.to_string(index=False))
print(stability.to_string(index=False))
print(coherence.to_string(index=False))
print(change.round(3).to_string(index=False))
print(convergence.round(3).to_string(index=False))
print(robustness.to_string())
print("Done. Figures are in", fig_dir, "and tables in", tab_dir)
