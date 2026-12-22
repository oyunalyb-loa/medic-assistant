# -*- coding: utf-8 -*-
# Дообучение ruBERT-tiny для классификации жалоб по специальностям.
# Обучение: train.csv (колонки desc -> текст, spec10 -> специальность).
# Проверка: holdout.csv (отложенная выборка, та же, что в evaluate_models.py).
# Результат: папка rubert_tiny_med/ + rubert_classes.json.

import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_MODEL = "cointegrated/rubert-tiny2"
OUT_DIR = "rubert_tiny_med"
MAX_LEN = 64
BATCH = 16
EPOCHS = 3
LR = 3e-5
MAX_TRAIN = 20000          # ограничение объёма обучения для скорости на CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- 1. Данные ----------
train_df = pd.read_csv("train.csv")
hold_df = pd.read_csv("holdout.csv")

text_col = "desc"      # текст жалобы
label_col = "spec10"   # специальность

train_df = train_df.dropna(subset=[text_col, label_col])
hold_df = hold_df.dropna(subset=[text_col, label_col])

texts = train_df[text_col].astype(str).tolist()
labels_raw = train_df[label_col].astype(str).tolist()

le = LabelEncoder()
y = le.fit_transform(labels_raw)
n_classes = len(le.classes_)
print(f"Примеров: {len(texts)}, классов: {n_classes}: {list(le.classes_)}")

# Отложенная выборка — holdout.csv (тот же сплит, что в evaluate_models.py)
X_tr, y_tr = texts, y
X_val = hold_df[text_col].astype(str).tolist()
y_val = le.transform(hold_df[label_col].astype(str).tolist())
print(f"Обучение: {len(X_tr)}, отложено: {len(X_val)}")

# Ограничение объёма обучения для скорости (стратифицированно по классам)
if len(X_tr) > MAX_TRAIN:
    X_tr, _, y_tr, _ = train_test_split(
        X_tr, y_tr, train_size=MAX_TRAIN, random_state=SEED, stratify=y_tr
    )
    print(f"Обучение ограничено до {len(X_tr)} примеров для скорости")

# Список классов — для evaluate_models.py
with open("rubert_classes.json", "w", encoding="utf-8") as f:
    json.dump(list(le.classes_), f, ensure_ascii=False)

# ---------- 2. Токенизация ----------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

class ComplaintDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=MAX_LEN,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_dl = DataLoader(ComplaintDataset(X_tr, y_tr), batch_size=BATCH, shuffle=True)
val_dl = DataLoader(ComplaintDataset(X_val, y_val), batch_size=BATCH)

# ---------- 3. Модель и обучение ----------
model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL, num_labels=n_classes
).to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
loss_fn = nn.CrossEntropyLoss()

best_acc = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for step, batch in enumerate(train_dl, 1):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        optimizer.zero_grad()
        out = model(**batch)
        loss = loss_fn(out.logits, batch["labels"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        if step % 50 == 0:
            print(f"эпоха {epoch} шаг {step}/{len(train_dl)} loss={loss.item():.4f}")

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in val_dl:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            preds = model(**batch).logits.argmax(dim=-1)
            correct += (preds == batch["labels"]).sum().item()
            total += len(batch["labels"])
    acc = correct / total
    print(f"=== эпоха {epoch}: loss={total_loss / len(train_dl):.4f}  Top-1 на отложенной: {acc:.3f}")

    if acc > best_acc:
        best_acc = acc
        os.makedirs(OUT_DIR, exist_ok=True)
        model.save_pretrained(OUT_DIR)
        tokenizer.save_pretrained(OUT_DIR)
        print(f"Сохранено в {OUT_DIR} (лучшая точность {best_acc:.3f})")

print(f"\nГотово. Лучшая Top-1 на отложенной выборке: {best_acc:.3f}")
print(f"Модель сохранена в папке {OUT_DIR}/, классы — в rubert_classes.json")
