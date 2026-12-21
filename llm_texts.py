import random
import requests
from knowledge_base import EXPLANATIONS

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.1"

SYSTEM = ("Ты помощник медицинского ассистента. Тебе дают готовую рекомендацию врача. "
          "Напиши пациенту короткое вежливое сообщение с этой рекомендацией. "
          "Запрещено: советовать лекарства, ставить диагнозы, менять специальность врача, "
          "добавлять новые медицинские советы. Отвечай по-русски, 2-3 предложения.")

# слова, которых не должно быть в ответе модели
FORBIDDEN = ["парацетамол", "ибупрофен", "анальгин", "но-шпа", "таблетк", "лекарств",
             "препарат", "диагноз", "антибиотик", "аспирин", "нимесил", "уголь",
             "сироп", "мазь", "капельниц", "укол", "сорбент", "спрей", "свеч",
             "гепарин", "корвалол", "валидол"]

# запасные шаблоны, если Ollama не запущена (несколько формулировок, случайный выбор)
TEMPLATES = [
    "По вашим жалобам лучше всего обратиться к {doc}. {reason} Есть еще жалобы?",
    "Рекомендую записаться к {doc}. {reason} Если симптомы усилятся, к врачу нужно попасть быстрее.",
    "Судя по тому, что вы описали, вам нужен {doc}. {reason}",
]

# короткая форма имени врача для проверки, что врач упомянут в ответе
SHORT = {"ЛОР": "лор"}

def ollama_reply(brief):
    try:
        r = requests.post(OLLAMA_URL, json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": brief}
            ],
            "stream": False,
            "options": {"num_predict": 60}
        }, timeout=15)
        return r.json()["message"]["content"].strip()
    except Exception:
        return None

def is_ok(text, doctor):
    low = text.lower()
    for w in FORBIDDEN:
        if w in low:
            return False
    key = SHORT.get(doctor, doctor.lower()[:6])
    return key in low

def generate_text(doctor, urgent=False):
    # скорая - текст всегда один, без языковой модели
    if urgent:
        return ("ВНИМАНИЕ! Обнаружен опасный симптом.\n"
                "Пожалуйста, НЕМЕДЛЕННО вызовите скорую (103/112)!")

    reason = EXPLANATIONS.get(doctor, "это связано с вашими жалобами")

    # передаем готовый результат модели: специальность и причина
    brief = ("Специальность: " + doctor + ". Причина: " + reason +
             ". Напиши пациенту коротко и вежливо, почему стоит обратиться к этому врачу.")
    answer = ollama_reply(brief)
    if answer is not None and is_ok(answer, doctor):
        return answer

    # языковая модель недоступна или ответ плохой - случайный шаблон
    return random.choice(TEMPLATES).format(doc=doctor, reason=reason)
