import math
import pandas as pd
import joblib
from catboost import CatBoostClassifier
from triage import predict_top

# доверительный интервал по формуле Вильсона
def wilson(k, n):
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return center - spread, center + spread

# красивая строка "74.2% (73.2-75.2)"
def percent(k, n):
    low, high = wilson(k, n)
    return str(round(k / n * 100, 1)) + "% (" + str(round(low * 100, 1)) + "-" + str(round(high * 100, 1)) + ")"

def main():
    print("Проверка на отложенной части (holdout.csv)...")
    df = pd.read_csv('holdout.csv')

    vec = joblib.load('tfidf_vectorizer.pkl')
    model = CatBoostClassifier()
    model.load_model('catboost_model.cbm')

    top1 = 0
    top3 = 0
    total = 0
    for i in range(len(df)):
        text = df['desc'].iloc[i]
        true_doc = df['spec10'].iloc[i]
        docs = predict_top(vec, model, text, 3)
        total += 1
        if true_doc in docs:
            top3 += 1
            if docs[0] == true_doc:
                top1 += 1
        if (i + 1) % 500 == 0:
            print("Проверено:", i + 1)

    print()
    print("Вопросов:", total)
    print("Top-1:", percent(top1, total))
    print("Top-3:", percent(top3, total))

if __name__ == "__main__":
    main()
