import pandas as pd
import joblib
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

def train():
    print("1. Загрузка train.csv...")
    df = pd.read_csv('train.csv')
    print("Примеров:", len(df))
    print(df['spec10'].value_counts())

    print("2. Векторизация текста (TF-IDF)...")
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 3))
    X = vectorizer.fit_transform(df['desc'])
    y = df['spec10']

    print("3. Обучение CatBoost (5-10 минут)...")
    model = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.08,
        depth=8,
        auto_class_weights="Balanced",  # редкие классы весят больше - лечим перекос к Терапевту
        verbose=100
    )
    model.fit(X, y)

    print("4. Сохранение...")
    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    model.save_model('catboost_model.cbm')
    print("Готово! Теперь запустите evaluate_models.py")

if __name__ == "__main__":
    train()
