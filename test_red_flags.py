from red_flags_data import URGENT, NORMAL
from triage import get_red_flag

def main():
    print("Проверка опасных сообщений...")
    missed = 0
    for item in URGENT:
        text = item[0]
        age = item[1]
        result = get_red_flag(text, age)
        if result is None:
            missed += 1
            print("FAIL: пропущено опасное сообщение -", text)
        else:
            print("OK:", text, "->", result)
    print("Итого опасных:", len(URGENT), ", пропущено:", missed)

    print()
    print("Проверка обычных сообщений...")
    false_alarm = 0
    for item in NORMAL:
        text = item[0]
        age = item[1]
        result = get_red_flag(text, age)
        if result is not None:
            false_alarm += 1
            print("FAIL: ложная тревога -", text, "->", result)
        else:
            print("OK:", text)
    print("Итого обычных:", len(NORMAL), ", ложных тревог:", false_alarm)

    print()
    if missed == 0 and false_alarm == 0:
        print("ВСЕ ТЕСТЫ ПРОЙДЕНЫ:", len(URGENT) + len(NORMAL),
              "проверок, ошибок 0")
    else:
        print("ЕСТЬ ОШИБКИ: пропущено", missed, ", ложных тревог", false_alarm)

    input("Нажмите Enter для выхода...")

if __name__ == "__main__":
    main()
