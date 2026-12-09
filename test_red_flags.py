from red_flags_data import URGENT, NORMAL
from triage import get_red_flag

def main():
    print("Проверка опасных сообщений...")
    missed = 0
    for item in URGENT:
        text = item[0]
        age = item[1]
        if get_red_flag(text, age) is None:
            missed += 1
            print("ПРОПУЩЕНО:", text)
    print("Опасных сообщений:", len(URGENT))
    print("Пропущено опасных:", missed, "из", len(URGENT))

    print()
    print("Проверка обычных сообщений...")
    false_alarm = 0
    for item in NORMAL:
        text = item[0]
        age = item[1]
        if get_red_flag(text, age) is not None:
            false_alarm += 1
            print("ЛОЖНАЯ ТРЕВОГА:", text)
    print("Обычных сообщений:", len(NORMAL))
    print("Ложных тревог:", false_alarm, "из", len(NORMAL))

if __name__ == "__main__":
    main()
