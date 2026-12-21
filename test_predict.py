import joblib
from catboost import CatBoostClassifier

vec = joblib.load("tfidf_vectorizer.pkl")
model = CatBoostClassifier()
model.load_model("catboost_model.cbm")

print("Классов в модели:", len(model.classes_))
print("Классы:", list(model.classes_))
print()

tests = ["болит горло", "болит живот", "кашель и температура",
         "болит спина", "высыпания на коже", "болит глаз",
         "больно писать", "ушиб руку", "болит голова"]
for t in tests:
    X = vec.transform([t])
    probs = model.predict_proba(X)[0]
    top3 = probs.argsort()[-3:][::-1]
    pairs = [(model.classes_[i], round(probs[i], 2)) for i in top3]
    print(t, "->", pairs)
