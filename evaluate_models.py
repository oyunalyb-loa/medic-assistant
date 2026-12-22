# -*- coding: utf-8 -*-
# Оценка трёх способов классификации жалоб: CatBoost + TF-IDF,
# llama3.1 (Ollama, few-shot) и дообученная ruBERT-tiny.
# Метрики: Top-1, 95% ДИ Уилсона, Top-3, время, N. Выборка: holdout.csv,
# классы сбалансированы (не более 100 на специальность).

import time
import math
import pandas as pd
import joblib
from collections import Counter

from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score

CLASSES = ["Гастроэнтеролог", "Гинеколог", "Дерматолог", "Невролог",
           "Офтальмолог", "Терапевт", "Уролог", "Хирург",
           "Отоларинголог", "Травматолог"]

# доверительный интервал Уилсона для доли (95%)
def wilson(p, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def top3_accuracy(y_true, probs, classes):
    hits = 0
    for yt, row in zip(y_true, probs):
        top3 = [classes[i] for i in row.argsort()[-3:][::-1]]
        if yt in top3:
            hits += 1
    return hits / len(y_true)

def main():
    print("Загрузка данных...")
    df = pd.read_csv("holdout.csv")
    df = df.dropna(subset=["desc", "spec10"])
    texts = df["desc"].astype(str).tolist()
    y_true = df["spec10"].astype(str).tolist()

    # уравниваем классы: берем не более 100 примеров на класс
    counter = Counter(y_true)
    keep_idx = []
    seen = Counter()
    for i, yt in enumerate(y_true):
        if seen[yt] < 100:
            keep_idx.append(i)
            seen[yt] += 1
    texts = [texts[i] for i in keep_idx]
    y_true = [y_true[i] for i in keep_idx]
    print("Примеров для оценки:", len(texts))

    results = []

    # --- CatBoost + TF-IDF ---
    print("Оценка CatBoost...")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    model = CatBoostClassifier()
    model.load_model("catboost_model.cbm")
    X = vectorizer.transform(texts)
    t0 = time.time()
    preds = model.predict(X)
    dt = time.time() - t0
    probs = model.predict_proba(X)
    top1 = accuracy_score(y_true, [c[0] for c in preds])
    top3 = top3_accuracy(y_true, probs, list(model.classes_))
    results.append(("CatBoost", top1, top3, dt, len(texts)))

    # --- llama3.1 (через Ollama, классификация few-shot) ---
    print("Оценка llama3.1 (это долго, по одному запросу на пример)...")
    try:
        import requests
        sample_n = min(100, len(texts))  # llama медленная - берем подвыборку
        hits1 = 0
        answered = 0
        t0 = time.time()
        for i in range(sample_n):
            prompt = ("Определи, к какому врачу направить пациента. Варианты: "
                      + ", ".join(CLASSES) + ".\n"
                      "Жалоба: " + texts[i] + "\n"
                      "Ответь только названием специальности из списка.")
            try:
                r = requests.post("http://localhost:11434/api/chat", json={
                    "model": "llama3.1",
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"num_predict": 10, "temperature": 0}
                }, timeout=60)
                answer = r.json()["message"]["content"].strip().lower()
            except Exception:
                continue  # один медленный запрос не роняет всю оценку
            match = [c for c in CLASSES if c.lower() in answer]
            if match and match[0] == y_true[i]:
                hits1 += 1
            answered += 1
        dt = time.time() - t0
        if answered > 0:
            print(f"llama3.1 ответила на {answered} из {sample_n} запросов")
            results.append(("llama3.1", hits1 / answered, None, dt, answered))
        else:
            print("llama3.1 не ответила ни на один запрос - проверьте, запущена ли Ollama")
    except Exception as e:
        print("llama3.1 недоступна:", e)

    # --- ruBERT-tiny (если сохранена) ---
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        print("Оценка ruBERT-tiny...")
        tok = AutoTokenizer.from_pretrained("rubert_tiny_med")
        net = AutoModelForSequenceClassification.from_pretrained("rubert_tiny_med")
        net.eval()

        # порядок меток — из rubert_classes.json (тот же порядок, что в LabelEncoder).
        # Конфиг модели хранит автогенерированные LABEL_i, поэтому id2label не подходит.
        try:
            import json
            with open("rubert_classes.json", encoding="utf-8") as f:
                labels_order = json.load(f)
        except FileNotFoundError:
            id2label = net.config.id2label
            labels_order = [id2label[i] for i in range(len(id2label))]
        print("Классы ruBERT:", labels_order)

        hits1, hits3 = 0, 0
        t0 = time.time()
        with torch.no_grad():
            for i in range(len(texts)):
                enc = tok(texts[i], truncation=True, max_length=64, return_tensors="pt")
                logits = net(**enc).logits[0]
                top3_idx = logits.argsort(descending=True)[:3]
                names3 = [labels_order[j] for j in top3_idx]
                if names3[0] == y_true[i]:
                    hits1 += 1
                if y_true[i] in names3:
                    hits3 += 1
        dt = time.time() - t0
        n = len(texts)
        results.append(("ruBERT-tiny", hits1 / n, hits3 / n, dt, n))
    except Exception as e:
        print("ruBERT-tiny недоступна:", e)

    # --- итоговая таблица ---
    print()
    print("=" * 78)
    print(f"{'Модель':<14}{'Top-1':>8}{'95% ДИ':>18}{'Top-3':>8}{'Время, с':>10}{'N':>8}")
    print("=" * 78)
    for name, t1, t3, dt, n in results:
        lo, hi = wilson(t1, n)
        t3s = f"{t3:.3f}" if t3 is not None else "—"
        print(f"{name:<14}{t1:>8.3f}{f'[{lo:.3f};{hi:.3f}]':>18}{t3s:>8}{dt:>10.1f}{n:>8}")
    print("=" * 78)

if __name__ == "__main__":
    main()
