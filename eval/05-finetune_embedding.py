import json
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

from config import DENSE_MODEL, EVAL_PATH, ROOT_PATH

OUTPUT_PATH = ROOT_PATH / "models" / "minilm-financebench"
EPOCHS = 3
BATCH_SIZE = 16

if __name__ == "__main__":
    # 1. Load the pairs
    with open(EVAL_PATH / "train_pairs.jsonl", encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    random.seed(42)
    random.shuffle(pairs)
    print(f"{len(pairs)} training pairs")

    # 2. Base model + loss
    model = SentenceTransformer(DENSE_MODEL)
    examples = [InputExample(texts=[p["question"], p["passage"]]) for p in pairs]
    loader = DataLoader(examples, shuffle=True, batch_size=BATCH_SIZE)
    # In a batch, each question must be closer to its own passage than to the 15 others
    loss = losses.MultipleNegativesRankingLoss(model)

    # 3. Training
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=EPOCHS,
        warmup_steps=int(0.1 * len(loader) * EPOCHS),
        show_progress_bar=True,
    )

    # 4. Save
    model.save(str(OUTPUT_PATH))
    print("Fine-tuned model saved in", OUTPUT_PATH)