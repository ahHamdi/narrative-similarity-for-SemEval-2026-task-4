import pandas as pd
import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.optim import AdamW

MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
CSV_PATH = "resources/plots_pt_en.autotrain.csv"

BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 3e-5
MAX_SEQ_LENGTH = 128

HF_REPO_ID = "ahmedHamdi/story-similarity-miniLM-L12-plots-pt-en"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = SentenceTransformer(MODEL_NAME, device=DEVICE)
model.max_seq_length = MAX_SEQ_LENGTH

df = pd.read_csv(CSV_PATH)

train_examples = [
    InputExample(
        texts=[
            f"Represent the plot: {row['plots_pt_en']}",
            f"Represent the plot: {row['plots_en']}"
        ]
    )
    for _, row in df.iterrows()
]

train_dataloader = DataLoader(
    train_examples,
    shuffle=True,
    batch_size=BATCH_SIZE,
    drop_last=True,
    pin_memory=torch.cuda.is_available()
)

train_loss = losses.MultipleNegativesRankingLoss(model)

# Training

warmup_steps = int(len(train_dataloader) * EPOCHS * 0.1)

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=EPOCHS,
    optimizer_class=AdamW,
    optimizer_params={"lr": LEARNING_RATE},
    warmup_steps=warmup_steps,
    output_path="finetuned_model",
    show_progress_bar=True,
)

model.push_to_hub(
    repo_id=HF_REPO_ID,
    commit_message="Model fine-tuned with pt-en plots"
)

print(f"Model pushed to https://huggingface.co/{HF_REPO_ID}")
