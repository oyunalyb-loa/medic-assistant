import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

CLASSES = ["Гастроэнтеролог", "Гинеколог", "Дерматолог", "Невролог",
           "Офтальмолог", "Терапевт", "Уролог", "Хирург",
           "Отоларинголог", "Травматолог"]

MAX_PER_CLASS = 3000  # берем не больше этого числа примеров на класс

def main():
    print("1. Загрузка датасета...")
    dataset = load_dataset("blinoff/medical_qa_ru_data",
                           split="train", revision="refs/convert/parquet")
    df = dataset.to_pandas()

    df = df[df['spec10'].notna() & (df['spec10'].isin(CLASSES))]
    df = df.dropna(subset=['desc'])
    df = df[df['desc'].str.len() > 10]

    print("До балансировки:")
    print(df['spec10'].value_counts())

    # выравниваем классы: у каждого не более MAX_PER_CLASS примеров
    balanced = []
    for cls in CLASSES:
        part = df[df['spec10'] == cls]
        if len(part) > MAX_PER_CLASS:
            part = part.sample(n=MAX_PER_CLASS, random_state=42)
        balanced.append(part)
        print(cls, "->", len(part), "примеров")
    df = pd.concat(balanced).sample(frac=1, random_state=42)  # перемешиваем

    print("Всего примеров:", len(df))

    print("2. Делим: 85% обучение, 15% holdout...")
    train_df, holdout_df = train_test_split(df, test_size=0.15,
                                            stratify=df['spec10'],
                                            random_state=42)

    train_df.to_csv('train.csv', index=False)
    holdout_df.to_csv('holdout.csv', index=False)
    print("train.csv:", len(train_df), "строк")
    print("holdout.csv:", len(holdout_df), "строк")

if __name__ == "__main__":
    main()
