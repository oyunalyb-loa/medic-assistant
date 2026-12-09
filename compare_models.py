import os
import random
import joblib
import requests
import pandas as pd
from catboost import CatBoostClassifier
from triage import predict_top
from evaluate import percent

DOCTORS = ["Невролог", "Гастроэнтеролог", "Кардиолог", "Гинеколог", "Терапевт",
           "Дерматолог", "ЛОР", "Офтальмолог", "Педиатр", "Психиатр", "Уролог", "Хирург"]

# --- 1. CatBoost: просто берем топ-3 из predict_top ---
def predict_catboost(vec, model, text):
    return predict_top(vec, model, text, 3)

# --- 2. ruBERT-tiny: обучаем один раз, потом загружаем из папки ---
def load_bert(train_df):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    labels = DOCTORS
    if os.path.exists('rubert_model'):
        print("Загружаю готовый ruBERT из папки rubert_model...")
        tokenizer = AutoTokenizer.from_pretrained('rubert_model')
        model = AutoModelForSequenceClassification.from_pretrained('rubert_model')
        return model, tokenizer, labels

    print("Обучение ruBERT-tiny (первый раз, занимает время)...")
    tokenizer = AutoTokenizer.from_pretrained("cointegrated/rubert-tiny2")
    model = AutoModelForSequenceClassification.from_pretrained("cointegrated/rubert-tiny2", num_labels=len(labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    texts = train_df['desc'].tolist()
    ys = []
    for spec in train_df['spec10']:
        ys.append(labels.index(spec))

    model.train()
    for epoch in range(2):
        order = list(range(len(texts)))
        random.shuffle(order)
        for start in range(0, len(order), 128):
            idx = order[start:start + 128]
            batch_texts = [texts[i][:200] for i in idx]
            batch = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors='pt')
            y = torch.tensor([ys[i] for i in idx])
            out = model(**batch, labels=y)
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print("Эпоха", epoch + 1, "закончена")

    model.save_pretrained('rubert_model')
    tokenizer.save_pretrained('rubert_model')
    return model, tokenizer, labels

def predict_bert(model, tokenizer, labels, text):
    import torch
    batch = tokenizer(text[:200], truncation=True, max_length=128, return_tensors='pt')
    with torch.no_grad():
        logits = model(**batch).logits
    probs = torch.softmax(logits, dim=1)[0].tolist()
    pairs = []
    for i in range(len(probs)):
        pairs.append([labels[i], probs[i]])
    pairs.sort(key=lambda p: p[1], reverse=True)
    return [pairs[0][0], pairs[1][0], pairs[2][0]]

# --- 3. Языковая модель через Ollama ---
def predict_llm(text):
    prompt = ("Пациент пишет жалобу: \"" + text + "\"\n"
              "Выбери одну специальность врача из списка: " + ", ".join(DOCTORS) + ".\n"
              "Ответь только названием специальности, без пояснений.")
    try:
        r = requests.post("http://localhost:11434/api/chat",
                          json={"model": "llama3.1",
                                "messages": [{"role": "user", "content": prompt}],
                                "stream": False},
                          timeout=60)
        answer = r.json()["message"]["content"].lower()
    except Exception:
        return None
    for doc in DOCTORS:
        if doc.lower() in answer:
            return [doc]
    return []

def main():
    df = pd.read_csv('holdout.csv')
    vec = joblib.load('tfidf_vectorizer.pkl')
    cb_model = CatBoostClassifier()
    cb_model.load_model('catboost_model.cbm')

    # CatBoost на всей отложенной части
    print("Проверка CatBoost...")
    cb_top1 = 0
    cb_top3 = 0
    for i in range(len(df)):
        docs = predict_catboost(vec, cb_model, df['desc'].iloc[i])
        true_doc = df['spec10'].iloc[i]
        if true_doc in docs:
            cb_top3 += 1
            if docs[0] == true_doc:
                cb_top1 += 1

    # ruBERT на всей отложенной части
    bert_model, tokenizer, labels = load_bert(pd.read_csv('train.csv'))
    print("Проверка ruBERT...")
    bert_top1 = 0
    bert_top3 = 0
    for i in range(len(df)):
        docs = predict_bert(bert_model, tokenizer, labels, df['desc'].iloc[i])
        true_doc = df['spec10'].iloc[i]
        if true_doc in docs:
            bert_top3 += 1
            if docs[0] == true_doc:
                bert_top1 += 1

    # LLM на 300 примерах (она медленная, вероятностей у нее нет)
    print("Проверка языковой модели (300 примеров)...")
    llm_top1 = 0
    llm_total = 0
    llm_available = True
    for i in range(300):
        result = predict_llm(df['desc'].iloc[i])
        if result is None:
            llm_available = False
            break
        llm_total += 1
        if df['spec10'].iloc[i] in result:
            llm_top1 += 1

    # одна таблица
    print()
    print("=" * 55)
    print("Способ | Top-1 | Top-3")
    print("CatBoost (TF-IDF) |", percent(cb_top1, len(df)), "|", str(round(cb_top3 / len(df) * 100, 1)) + "%")
    print("ruBERT-tiny |", percent(bert_top1, len(df)), "|", str(round(bert_top3 / len(df) * 100, 1)) + "%")
    if llm_available:
        print("Языковая модель (llama3.1) |", percent(llm_top1, llm_total), "| -")
    else:
        print("Языковая модель | недоступна (запустите ollama serve) | -")
    print("=" * 55)

    rows = [
        ["Способ", "Top-1", "Top-3"],
        ["CatBoost (TF-IDF)", percent(cb_top1, len(df)), str(round(cb_top3 / len(df) * 100, 1)) + "%"],
        ["ruBERT-tiny", percent(bert_top1, len(df)), str(round(bert_top3 / len(df) * 100, 1)) + "%"],
    ]
    if llm_available:
        rows.append(["Языковая модель (llama3.1)", percent(llm_top1, llm_total), "-"])
    pd.DataFrame(rows[1:], columns=rows[0]).to_csv('compare_results.csv', index=False)
    print("Таблица сохранена в compare_results.csv")

if __name__ == "__main__":
    main()
