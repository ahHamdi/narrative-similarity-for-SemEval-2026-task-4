import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load data from 3 cols csv (anchor, positive, negative)

df = pd.read_csv("triplets_EN.csv")

anchors = df["anchor"].tolist()
positives = df["positive"].tolist()
negatives = df["negative"].tolist()


models = {

    "MiniLM-L6": {
        "Baseline": "sentence-transformers/all-MiniLM-L6-v2",
        "Fine-tuned": "ahmedHamdi/narrative-similarity-pt-en-miniLM-L6",
        "Fine-tuned + Entity Masking": "ahmedHamdi/narrative-similarity-pt-en-masked-miniLM-L6"
    },

    "MiniLM-L12": {
        "Baseline": "sentence-transformers/all-MiniLM-L12-v2",
        "Fine-tuned": "ahmedHamdi/story-similarity-miniLM-L12-plots-pt-en",
        "Fine-tuned + Entity Masking": "ahmedHamdi/story-similarity-miniLM-L12-plots-pt-en-NE-Masked"
    },

    "Mpnet": {
        "Baseline": "sentence-transformers/all-mpnet-base-v2",
        "Fine-tuned": "ahmedHamdi/story-similarity-mpnet-plots-pt-en",
        "Fine-tuned + Entity Masking": "ahmedHamdi/story-similarity-mpnet-plots-pt-en-NE-Masked"
    }
}


def compute_similarities(model_name):

    model = SentenceTransformer(model_name)

    emb_anchor = model.encode(anchors, convert_to_numpy=True, batch_size=32, show_progress_bar=True)
    emb_pos = model.encode(positives, convert_to_numpy=True, batch_size=32, show_progress_bar=True)
    emb_neg = model.encode(negatives, convert_to_numpy=True, batch_size=32, show_progress_bar=True)

    sim_ap = np.sum(emb_anchor * emb_pos, axis=1) / (
        np.linalg.norm(emb_anchor, axis=1) * np.linalg.norm(emb_pos, axis=1)
    )

    sim_an = np.sum(emb_anchor * emb_neg, axis=1) / (
        np.linalg.norm(emb_anchor, axis=1) * np.linalg.norm(emb_neg, axis=1)
    )

    delta = sim_ap - sim_an

    return delta

all_deltas = {}

for baseline_name, variants in models.items():

    print(f"\nProcessing {baseline_name}")

    all_deltas[baseline_name] = {}

    for variant_name, model_path in variants.items():

        print(f"  → {variant_name}")
        delta = compute_similarities(model_path)
        all_deltas[baseline_name][variant_name] = delta

fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for ax, (baseline_name, variant_dict) in zip(axes, all_deltas.items()):

    for label, delta in variant_dict.items():
        sns.kdeplot(delta, ax=ax, fill=True, alpha=0.3, label=label)

    ax.axvline(0)
    ax.set_title(baseline_name)
    ax.set_xlabel("Δ = sim(anchor, positive) - sim(anchor, negative)")
    ax.legend()

axes[0].set_ylabel("Density")

plt.tight_layout()
plt.savefig("delta_distribution_comparison.pdf", dpi=300, bbox_inches="tight")
plt.show()


def summarize(delta):
    return np.mean(delta), np.std(delta), np.mean(delta > 0)

for baseline_name, variant_dict in all_deltas.items():
    print(f"\n{baseline_name}")
    for label, delta in variant_dict.items():
        mean, std, acc = summarize(delta)
        print(f"{label:30s} mean={mean:.4f}  std={std:.4f}  acc={acc:.4f}")