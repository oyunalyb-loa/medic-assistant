import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

CLASSES = ["Невролог", "Гастроэнтеролог", "Кардиолог", "Гинеколог", "Терапевт",
           "Дерматолог", "ЛОР", "Офтальмолог", "Педиатр", "Психиатр", "Уролог", "Хирург"]

def main():
    print("1. Загрузка датасета...")
    dataset = load_dataset("blinoff/medical_qa_ru_data", split="train", revision="refs/convert/parquet")
    df = dataset.to_pandas()

    # оставляем только нужные специальности и непустые жалобы
    df = df[df['spec10'].notna() & (df['spec10'] != '')]
    df = df[df['spec10'].isin(CLASSES)]
    df = df.dropna(subset=['desc'])
    df = df[df['desc'].str.len() > 10]

    print("2. Отбираем 50000 примеров...")
    df = df.sample(n=min(50000, len(df)), random_state=42)

    print("3. Делим: 85% обучение, 15% отложенная часть (holdout)...")
    train_df, holdout_df = train_test_split(df, test_size=0.15, random_state=42)

    train_df.to_csv('train.csv', index=False)
    holdout_df.to_csv('holdout.csv', index=False)
    print("train.csv:", len(train_df), "строк")
    print("holdout.csv:", len(holdout_df), "строк")

if __name__ == "__main__":
    main()
