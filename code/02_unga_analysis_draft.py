# Step 2: topic modelling of West African UNGA speeches (draft analysis)
#
# Three questions:
#   RQ1 - what topics do West African leaders talk about at the UN,
#         and how do they change across sessions?
#   RQ2 - how similar are the countries' agendas?
#   RQ3 - did the speeches of Mali, Guinea and Burkina Faso change
#         after their coups?
#
# Input:  data/unga_speeches_with_themes.csv (82 speeches, 7 countries,
#         sessions 67-80, French speeches already translated to English)
# Output: figures and tables in outputs/
#
# This is a revised version of the scripts in early_versions/.
# Results are still a draft.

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
from sklearn.decomposition import LatentDirichletAllocation, PCA
from sklearn.metrics.pairwise import cosine_similarity
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist

# Setup

# NLTK data (only downloads the first time)
for pkg in ["punkt", "punkt_tab", "wordnet", "omw-1.4", "stopwords"]:
    nltk.download(pkg, quiet=True)

# paths are relative to this script
here = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(here, "..", "data", "unga_speeches_with_themes.csv")

out_dir = os.path.join(here, "..", "outputs")
fig_dir = os.path.join(out_dir, "figures")
tab_dir = os.path.join(out_dir, "tables")
os.makedirs(fig_dir, exist_ok=True)
os.makedirs(tab_dir, exist_ok=True)

# 1. Load the corpus

df = pd.read_csv(input_path, encoding="utf-8")

required_cols = [
    "speech_cleaned", "speech", "session", "country",
    "Official_language", "Coup_period"
]
for col in required_cols:
    assert col in df.columns, f"{col} column not found"

df["session"] = pd.to_numeric(df["session"], errors="coerce")
df = df.dropna(subset=["session"]).copy()
df["session"] = df["session"].astype(int)

# 2. Preprocessing

english_stop = set(stopwords.words("english"))

custom_stop = {
    "page", "statement", "general", "assembly", "united", "nations",
    "nation", "mr", "president", "excellency", "excellencies",
    "session", "unga", "delegate", "delegation", "honourable",
    "honorable", "chairman", "chairperson", "gentleman", "lady",
    "ha", "u", "un", "must", "p", "e", "g", "buhari", "muhammadu",
    "rio", "one", "would"
}

lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """
    Lowercase, tokenize, keep alphabetic tokens only,
    remove stopwords/custom stopwords, then lemmatize.
    """
    if pd.isna(text):
        return []

    text = str(text).lower()
    tokens = word_tokenize(text)

    cleaned = []
    for tok in tokens:
        if not re.fullmatch(r"[a-z]+", tok):
            continue

        if tok in english_stop or tok in custom_stop:
            continue

        lemma = lemmatizer.lemmatize(tok)

        if lemma in english_stop or lemma in custom_stop:
            continue

        cleaned.append(lemma)

    return cleaned

df["tokens_raw"] = df["speech_cleaned"].apply(preprocess_text)
df["doc_text_for_lda"] = df["tokens_raw"].apply(lambda x: " ".join(x))

# Save processed data
df.to_csv(os.path.join(tab_dir, "processed_raw_speeches_with_tokens.csv"), index=False, encoding="utf-8")

# 3. Basic descriptive tables

# 3.1 Token counts by country
country_token_counts = (
    df.groupby("country")["tokens_raw"]
      .apply(lambda col: sum(len(tokens) for tokens in col))
      .reset_index(name="total_tokens")
      .sort_values("total_tokens", ascending=False)
)
country_token_counts.to_csv(os.path.join(tab_dir, "token_counts_by_country.csv"), index=False, encoding="utf-8")

# 3.2 Token counts by session
session_token_counts = (
    df.groupby("session")["tokens_raw"]
      .apply(lambda col: sum(len(tokens) for tokens in col))
      .reset_index(name="total_tokens")
      .sort_values("session")
)
session_token_counts.to_csv(os.path.join(tab_dir, "token_counts_by_session.csv"), index=False, encoding="utf-8")

# 3.3 Overall top words
expl_all = df[["country", "session", "Official_language", "tokens_raw"]].explode("tokens_raw")
expl_all = expl_all.dropna(subset=["tokens_raw"]).rename(columns={"tokens_raw": "token"})

overall_top_words = (
    expl_all.groupby("token")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
)

overall_top_words.to_csv(os.path.join(tab_dir, "overall_top_words.csv"), index=False, encoding="utf-8")

# 4. LDA topic model

df_lda = df.reset_index(drop=True).reset_index().rename(columns={"index": "doc_id"})
docs_tokens = df_lda["tokens_raw"].tolist()

vectorizer = CountVectorizer(
    tokenizer=lambda x: x,
    preprocessor=lambda x: x,
    token_pattern=None,
    min_df=2,
    max_df=0.9
)

X = vectorizer.fit_transform(docs_tokens)

n_topics = 7
n_top_words = 10

lda = LatentDirichletAllocation(
    n_components=n_topics,
    random_state=123,
    learning_method="batch"
)
lda.fit(X)

feature_names = vectorizer.get_feature_names_out()
doc_topic_dist = lda.transform(X)

# Save LDA artifacts
np.savez(
    os.path.join(tab_dir, "lda_7_topics_artifacts.npz"),
    components=lda.components_,
    doc_topic=doc_topic_dist
)

# 5. Tables to help interpret the topics

# 5.1 Topic-word table
topic_rows = []
for topic_idx, topic in enumerate(lda.components_):
    top_indices = topic.argsort()[::-1][:n_top_words]
    for rank, idx in enumerate(top_indices, start=1):
        topic_rows.append({
            "topic": topic_idx + 1,
            "rank": rank,
            "word": feature_names[idx],
            "weight": topic[idx]
        })

topic_words_long = pd.DataFrame(topic_rows)
topic_words_long.to_csv(os.path.join(tab_dir, "rq1_topics_topic_words_long.csv"), index=False, encoding="utf-8")

# 5.2 Topic-word wide table (easy to read)
topic_words_wide_rows = []
for topic_num in range(1, n_topics + 1):
    sub = topic_words_long[topic_words_long["topic"] == topic_num].sort_values("rank")
    row = {"topic": topic_num}
    for _, r in sub.iterrows():
        row[f"word_{int(r['rank'])}"] = r["word"]
        row[f"weight_{int(r['rank'])}"] = r["weight"]
    row["top_words_joined"] = ", ".join(sub["word"].tolist())
    topic_words_wide_rows.append(row)

topic_words_wide = pd.DataFrame(topic_words_wide_rows)
topic_words_wide.to_csv(os.path.join(tab_dir, "rq1_topics_topic_words_wide.csv"), index=False, encoding="utf-8")

# 5.3 Document-topic tables
doc_topics_wide = pd.DataFrame(
    doc_topic_dist,
    columns=[f"topic_{k+1}" for k in range(n_topics)]
)
doc_topics_wide["doc_id"] = df_lda["doc_id"]
doc_topics_wide["session"] = df_lda["session"].values
doc_topics_wide["country"] = df_lda["country"].values
doc_topics_wide["Official_language"] = df_lda["Official_language"].values
doc_topics_wide["Coup_period"] = df_lda["Coup_period"].values

doc_topics_wide.to_csv(os.path.join(tab_dir, "rq1_topics_doc_topics_wide.csv"), index=False, encoding="utf-8")

doc_topics_long = doc_topics_wide.melt(
    id_vars=["doc_id", "session", "country", "Official_language", "Coup_period"],
    var_name="topic",
    value_name="gamma"
)
doc_topics_long["topic"] = doc_topics_long["topic"].str.replace("topic_", "", regex=False).astype(int)
doc_topics_long.to_csv(os.path.join(tab_dir, "rq1_topics_doc_topics_long.csv"), index=False, encoding="utf-8")

# 5.4 Country-topic average table
country_topic = (
    doc_topics_long.groupby(["country", "topic"])["gamma"]
    .mean()
    .reset_index()
)

country_topic_wide = (
    country_topic.pivot(index="country", columns="topic", values="gamma")
    .fillna(0)
    .reset_index()
)
country_topic_wide.columns = ["country"] + [f"topic_{int(c)}" for c in country_topic_wide.columns[1:]]
country_topic_wide.to_csv(os.path.join(tab_dir, "rq2_country_topic_averages.csv"), index=False, encoding="utf-8")

# 5.5 Session-topic average table
session_topic = (
    doc_topics_long.groupby(["session", "topic"])["gamma"]
    .mean()
    .reset_index()
)

session_topic_wide = (
    session_topic.pivot(index="session", columns="topic", values="gamma")
    .fillna(0)
    .reset_index()
)
session_topic_wide.columns = ["session"] + [f"topic_{int(c)}" for c in session_topic_wide.columns[1:]]
session_topic_wide.to_csv(os.path.join(tab_dir, "rq1_topics_session_topic_averages.csv"), index=False, encoding="utf-8")

# 6. RQ1 - top words per topic

topic_colors = [
    "tab:blue", "tab:orange", "tab:green", "tab:red",
    "tab:purple", "tab:brown", "tab:pink"
]

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.flatten()

for topic_idx in range(n_topics):
    ax = axes[topic_idx]
    topic = lda.components_[topic_idx]
    top_indices = topic.argsort()[::-1][:n_top_words]
    top_words = feature_names[top_indices]
    top_weights = topic[top_indices]

    ax.barh(top_words[::-1], top_weights[::-1], color=topic_colors[topic_idx % len(topic_colors)])
    ax.set_title(f"Topic {topic_idx + 1}", fontsize=11)
    ax.set_xlabel("Weight")
    ax.tick_params(axis="y", labelsize=9)

# Turn off unused panel
for j in range(n_topics, len(axes)):
    axes[j].axis("off")

plt.suptitle("Top words for the 7 LDA topics", fontsize=14, y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(fig_dir, "rq1_topics_grid.png"), dpi=300, bbox_inches="tight")
plt.close()

# 7. RQ1 - topic share over time (line chart)

session_topic_plot = (
    session_topic.copy()
    .sort_values(["topic", "session"])
)

plt.figure(figsize=(10, 6))
for topic_num in sorted(session_topic_plot["topic"].unique()):
    sub = session_topic_plot[session_topic_plot["topic"] == topic_num]
    plt.plot(sub["session"], sub["gamma"], marker="o", linewidth=2, label=f"Topic {topic_num}")

plt.xlabel("UNGA session")
plt.ylabel("Average topic proportion")
plt.title("Topic prevalence across sessions")
plt.legend(ncol=2, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "rq1_topics_prevalence_line.png"), dpi=300, bbox_inches="tight")
plt.close()

# 8. RQ1 - topic share over time (stacked)

session_topic_matrix = (
    session_topic.pivot(index="session", columns="topic", values="gamma")
    .fillna(0)
    .sort_index()
)

x_vals = session_topic_matrix.index.values
y_vals = [session_topic_matrix[col].values for col in session_topic_matrix.columns]

plt.figure(figsize=(10, 6))
plt.stackplot(x_vals, y_vals, labels=[f"Topic {c}" for c in session_topic_matrix.columns])
plt.xlabel("UNGA session")
plt.ylabel("Average topic proportion")
plt.title("Topic prevalence across sessions")
plt.legend(loc="upper left", ncol=2, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "rq1_topics_prevalence_stacked.png"), dpi=300, bbox_inches="tight")
plt.close()

# 9. Most frequent words overall

top15 = overall_top_words.head(15).sort_values("count", ascending=True)

plt.figure(figsize=(8, 6))
plt.barh(top15["token"], top15["count"])
plt.xlabel("Frequency")
plt.title("Most frequent words in raw speeches")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "rq1_top_words_overall.png"), dpi=300, bbox_inches="tight")
plt.close()

# 10. RQ2 - how similar are the countries?

country_topic_matrix = (
    country_topic.pivot(index="country", columns="topic", values="gamma")
    .fillna(0)
)

country_names = list(country_topic_matrix.index)
country_vecs = country_topic_matrix.values

# 10.1 Cosine similarity matrix and table
sim_matrix = cosine_similarity(country_vecs, country_vecs)
sim_df = pd.DataFrame(sim_matrix, index=country_names, columns=country_names)
sim_df.to_csv(os.path.join(tab_dir, "rq2_country_cosine_similarity_matrix.csv"), encoding="utf-8")

# 10.2 Cluster order for better heatmap ordering
dist_condensed = pdist(country_vecs, metric="cosine")
Z = linkage(dist_condensed, method="average")
dendro_info = dendrogram(Z, labels=country_names, no_plot=True)
cluster_order = dendro_info["ivl"]

country_topic_matrix_ord = country_topic_matrix.loc[cluster_order]
sim_matrix_ord = cosine_similarity(country_topic_matrix_ord.values)
sim_df_ord = pd.DataFrame(sim_matrix_ord, index=cluster_order, columns=cluster_order)
sim_df_ord.to_csv(os.path.join(tab_dir, "rq2_country_cosine_similarity_matrix_cluster_order.csv"), encoding="utf-8")

# 10.3 Heatmap
plt.figure(figsize=(8, 6))
im = plt.imshow(sim_matrix_ord, vmin=0, vmax=1, cmap="viridis_r")
plt.colorbar(im, label="Cosine similarity")
plt.xticks(range(len(cluster_order)), cluster_order, rotation=90)
plt.yticks(range(len(cluster_order)), cluster_order)
plt.title("Country similarity in topic space")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "rq2_country_similarity_heatmap.png"), dpi=300, bbox_inches="tight")
plt.close()

# 10.4 Dendrogram
plt.figure(figsize=(8, 5))
dendrogram(
    Z,
    labels=country_names,
    orientation="right",
    leaf_font_size=9
)
plt.xlabel("Cosine distance")
plt.title("Hierarchical clustering of countries")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "rq2_country_dendrogram.png"), dpi=300, bbox_inches="tight")
plt.close()

# 10.5 PCA plot
country_lang = (
    df[["country", "Official_language"]]
    .drop_duplicates()
    .set_index("country")["Official_language"]
)

country_lang_ordered = country_lang.reindex(country_names)
lang_unique = country_lang_ordered.dropna().unique()

palette = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
lang_color_map = {lang: palette[i % len(palette)] for i, lang in enumerate(lang_unique)}
default_color = "tab:gray"

colors = [lang_color_map.get(country_lang_ordered.loc[c], default_color) for c in country_names]

pca = PCA(n_components=2, random_state=123)
coords_2d = pca.fit_transform(country_vecs)

pca_df = pd.DataFrame({
    "country": country_names,
    "pc1": coords_2d[:, 0],
    "pc2": coords_2d[:, 1],
    "Official_language": [country_lang_ordered.loc[c] for c in country_names]
})
pca_df.to_csv(os.path.join(tab_dir, "rq2_country_pca_coordinates.csv"), index=False, encoding="utf-8")

plt.figure(figsize=(8, 6))
plt.scatter(coords_2d[:, 0], coords_2d[:, 1], c=colors, s=90, edgecolor="k")

for x, y, name in zip(coords_2d[:, 0], coords_2d[:, 1], country_names):
    plt.text(x, y, name, fontsize=9, ha="center", va="center")

handles = []
for lang, col in lang_color_map.items():
    handles.append(
        plt.Line2D([0], [0], marker="o", color="w", label=lang,
                   markerfacecolor=col, markersize=8, markeredgecolor="k")
    )
if handles:
    plt.legend(handles=handles, title="Official language", loc="best")

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Countries in LDA topic space")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "rq2_country_pca.png"), dpi=300, bbox_inches="tight")
plt.close()

# 11. RQ3 - did the speeches change after the coups?

coup_countries = ["Mali", "Guinea", "Burkina Faso"]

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

mean_topics.to_csv(os.path.join(tab_dir, "rq3_coup_mean_topics_long.csv"), index=False, encoding="utf-8")

mean_topics_wide = (
    mean_topics
    .pivot_table(index=["country", "Coup_period"], columns="topic", values="gamma", fill_value=0)
    .reset_index()
)
mean_topics_wide.columns = ["country", "Coup_period"] + [f"topic_{int(c)}" for c in mean_topics_wide.columns[2:]]
mean_topics_wide.to_csv(os.path.join(tab_dir, "rq3_coup_mean_topics_wide.csv"), index=False, encoding="utf-8")

# 11.1 Combined faceted pre/post figure
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for ax, country in zip(axes, coup_countries):
    sub = mean_topics[mean_topics["country"] == country].copy()
    pivot = sub.pivot(index="topic", columns="Coup_period", values="gamma").fillna(0).sort_index()

    topics = pivot.index.astype(int).tolist()
    pre = pivot["No"].values if "No" in pivot.columns else np.zeros(len(topics))
    post = pivot["Yes"].values if "Yes" in pivot.columns else np.zeros(len(topics))

    x = np.arange(len(topics))
    width = 0.35

    ax.bar(x - width/2, pre, width=width, label="Pre-coup", color="tab:blue")
    ax.bar(x + width/2, post, width=width, label="Post-coup", color="tab:red")
    ax.set_xticks(x)
    ax.set_xticklabels(topics)
    ax.set_xlabel("Topic")
    ax.set_title(country)

axes[0].set_ylabel("Mean topic proportion")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2)
fig.suptitle("Topic emphasis before and after coups", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "rq3_coup_topics_pre_post_combined.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# 11.2 Combined faceted difference figure (post - pre)
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for ax, country in zip(axes, coup_countries):
    sub = mean_topics[mean_topics["country"] == country].copy()
    pivot = sub.pivot(index="topic", columns="Coup_period", values="gamma").fillna(0).sort_index()

    diff = pivot.get("Yes", 0) - pivot.get("No", 0)
    topics = diff.index.astype(int).tolist()
    diff_values = diff.values

    colors_diff = ["tab:green" if d > 0 else "tab:orange" for d in diff_values]
    ax.bar(topics, diff_values, color=colors_diff)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(topics)
    ax.set_xlabel("Topic")
    ax.set_title(country)

axes[0].set_ylabel("Change in mean topic proportion")
fig.suptitle("Post-coup minus pre-coup topic change", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "rq3_coup_topic_change_combined.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# 11.3 Pre/post cosine distance by country
cp_matrix = (
    mean_topics
    .pivot_table(index=["country", "Coup_period"], columns="topic", values="gamma", fill_value=0)
)

pre_post_rows = []
for country in coup_countries:
    if (country, "No") in cp_matrix.index and (country, "Yes") in cp_matrix.index:
        vec_pre = cp_matrix.loc[(country, "No")].values.reshape(1, -1)
        vec_post = cp_matrix.loc[(country, "Yes")].values.reshape(1, -1)
        sim = cosine_similarity(vec_pre, vec_post)[0, 0]
        dist = 1 - sim
        pre_post_rows.append({
            "country": country,
            "cosine_similarity": sim,
            "cosine_distance": dist
        })

pre_post_df = pd.DataFrame(pre_post_rows)
pre_post_df.to_csv(os.path.join(tab_dir, "rq3_coup_pre_post_cosine_distance_by_country.csv"), index=False, encoding="utf-8")

if not pre_post_df.empty:
    plt.figure(figsize=(7, 5))
    plt.bar(pre_post_df["country"], pre_post_df["cosine_distance"], color="tab:blue")
    plt.ylabel("Cosine distance")
    plt.title("Distance between pre- and post-coup topic profiles")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "rq3_coup_pre_post_distance.png"), dpi=300, bbox_inches="tight")
    plt.close()

# 11.4 Distances between post-coup profiles across countries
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
        sim = cosine_similarity(post_vecs[c1], post_vecs[c2])[0, 0]
        dist = 1 - sim
        pairs.append({
            "pair": f"{c1}–{c2}",
            "cosine_similarity": sim,
            "cosine_distance": dist
        })

pairs_df = pd.DataFrame(pairs)
pairs_df.to_csv(os.path.join(tab_dir, "rq3_post_coup_between_country_distances.csv"), index=False, encoding="utf-8")

if not pairs_df.empty:
    plt.figure(figsize=(7, 5))
    plt.bar(pairs_df["pair"], pairs_df["cosine_distance"], color="tab:purple")
    plt.ylabel("Cosine distance")
    plt.title("Distance between post-coup country profiles")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "rq3_post_coup_between_country_distance.png"), dpi=300, bbox_inches="tight")
    plt.close()

# 12. Country topic profiles (heatmap)

country_topic_heat = country_topic_matrix.copy()

plt.figure(figsize=(8, 6))
im = plt.imshow(country_topic_heat.values, aspect="auto", cmap="viridis")
plt.colorbar(im, label="Average topic proportion")
plt.xticks(range(country_topic_heat.shape[1]), [f"Topic {c}" for c in country_topic_heat.columns], rotation=45)
plt.yticks(range(country_topic_heat.shape[0]), country_topic_heat.index)
plt.title("Country average topic profiles")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "rq2_country_topic_heatmap.png"), dpi=300, bbox_inches="tight")
plt.close()

print("Done. Figures are in", fig_dir)
print("Tables are in", tab_dir)
