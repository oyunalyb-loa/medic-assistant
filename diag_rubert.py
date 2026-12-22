# -*- coding: utf-8 -*-
# Проверка: как ruBERT реально предсказывает на holdout.csv
import json
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("rubert_tiny_med")
model = AutoModelForSequenceClassification.from_pretrained("rubert_tiny_med")
model.eval()

classes = json.load(open("rubert_classes.json", encoding="utf-8"))
print("Классы из rubert_classes.json:", classes)

df = pd.read_csv("holdout.csv").dropna(subset=["desc", "spec10"]).head(10)
enc = tok(list(df["desc"].astype(str)), truncation=True, max_length=64,
          padding=True, return_tensors="pt")
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, -1)
idx = probs.argmax(-1)

for t, p in zip(df["spec10"].astype(str), idx.tolist()):
    print(f"верно: {t:20} предсказано: {classes[p]}")
