import time
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---------- НАСТРОЙКИ ----------
CSV_FILE = "train.csv"
TEXT_COL = "desc"
LABEL_COL = "spec10"
MAX_SAMPLES = 15000   # 0 = обучать на всём train.csv (точнее, но дольше)
EPOCHS = 2
BATCH = 16
MAX_LEN = 128
MODEL_NAME = "cointegrated/rubert-tiny2"
SAVE_DIR = "rubert_model"
# -------------------------------

df = pd.read_csv(CSV_FILE).dropna(subset=[TEXT_COL, LABEL_COL])
classes = sorted(df[LABEL_COL].astype(str).unique())
label2id = {c: i for i, c in enumerate(classes)}
print("Классы:", classes)

if MAX_SAMPLES and len(df) > MAX_SAMPLES:
    df = df.sample(n=MAX_SAMPLES, random_state=42).reset_index(drop=True)
print("Обучающих примеров:", len(df))

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(classes),
    id2label={i: c for i, c in enumerate(classes)},
    label2id=label2id,
)

texts = df[TEXT_COL].astype(str).tolist()
labels = [label2id[str(c)] for c in df[LABEL_COL]]

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
print("Устройство:", device)

model.train()
t0 = time.time()
for epoch in range(EPOCHS):
    total_loss = 0.0
    steps = 0
    order = torch.randperm(len(texts)).tolist()
    for start in range(0, len(order), BATCH):
        idx = order[start:start + BATCH]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                  max_length=MAX_LEN, return_tensors="pt").to(device)
        y = torch.tensor([labels[i] for i in idx]).to(device)
        out = model(**enc, labels=y)
        out.loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += out.loss.item()
        steps += 1
        if steps % 50 == 0:
            print("эпоха", epoch + 1, "шаг", steps, "loss:", round(total_loss / steps, 4))

print("Обучение заняло:", round((time.time() - t0) / 60, 1), "мин")
model.save_pretrained(SAVE_DIR)
tok.save_pretrained(SAVE_DIR)
print("Модель сохранена в папку", SAVE_DIR)
input("Нажмите Enter для выхода...")
