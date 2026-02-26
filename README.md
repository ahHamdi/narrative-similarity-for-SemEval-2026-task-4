# Narrative Similarity

![Python](https://img.shields.io/badge/Python-3.9%2B%20(tested%203.12)-blue)

## FineTuning 
To fine-tune a model using our resource, run:

```bash
python plots_finetuning.py
```

Before launching the script, make sure to:

* Update the HF_repository variable with the name of the Hugging Face repository where you want to push your model.
* Add your Hugging Face login credentials or HF_token if required.

## Entity Masking

To use entity masking:
* Use the version of the resource containing masked named entities (NEs).
* Train and evaluate on the corresponding dataset with masked NEs.

If you want to mask additional NE types, modify the script and add the desired entity types there.

```bash
python mask_NEs.py
```

For fair evaluation, you must unmask named entities in your model outputs before running the final evaluation.

```bash
python unmask_NEs.py
```

## Track A – Embedding-Based Similarity Baseline

This script runs an embedding-based similarity baseline for **Track A** using
[SentenceTransformers](https://www.sbert.net/).

Given an `anchor_text` and two candidate texts (`text_a`, `text_b`), the script
predicts which candidate is closer to the anchor using cosine similarity of
sentence embeddings.

The output is written as **JSONL** and matches the expected evaluation format.

### Evaluation

```bash
python run_track_a.py \
  --model your model
```

To add a model, modify `MODEL_CHOICES` in `run_track_a.py`.

## Track B – Embedding Vector Generation Baseline

This script runs an embedding-based baseline for **Track B** using
[SentenceTransformers](https://www.sbert.net/).

Given an `anchor_text`, the script produces a vector representation. These representations should have a cosine similarity that aligns with the underlying stories’ narrative similarities.

The output is a set of embeddings in a **JSONL** (a list of floats in the embeddings property) or numpy serialized file **npy**.
This matches the expected evaluation format.

### Evaluation

```bash
python run_track_b.py \
  --model your_model
```

To add a model, modify `MODEL_CHOICES` in `run_track_b.py`.