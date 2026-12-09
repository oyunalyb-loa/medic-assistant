import re

# исправление опечаток
def fix_typos(text):
    t = text.lower()
    mistakes = {
        "жывот": "живот",
        "жинот": "живот",
        "жтвот": "живот",
        "девока": "девочка",
        "девачка": "девочка",
        "девочька": "девочка",
        "малчик": "мальчик",
        "мальчек": "мальчик",
        "тампература": "температура",
        "тимпература": "температура",
        "кашаль": "кашель",
        "кашол": "кашель",
        "баль": "боль"
    }
    for wrong in mistakes:
        if wrong in t:
            t = t.replace(wrong, mistakes[wrong])
    return t

# определение пола
def get_gender(text):
    t = fix_typos(text)
    male_words = ["муж", "мальчик", "парень", "сын", "отец"]
    female_words = ["жен", "девочка", "девушк", "дочь", "мать"]
    for w in male_words:
        if w in t:
            return "Мужской"
    for w in female_words:
        if w in t:
            return "Женский"
    return None

# определение возраста
def get_age(text):
    t = fix_typos(text)
    match_m = re.search(r'(\d+[,?]\d*)\s*(месяц|мес)', t)
    if match_m:
        return int(float(match_m.group(1).replace(',', '.')) / 12)
    match_y = re.search(r'(\d{1,2})\s*(год|лет|года)?', t)
    if match_y:
        return int(match_y.group(1))
    return None

# определение симптомов
def get_topics(text):
    t = fix_typos(text)
    topics = []
    topic_words = {
        "живот": ["живот", "желудок", "тошнит"],
        "голова": ["голова", "мигрень", "висок"],
        "сердц": ["сердц", "грудь"],
        "спина": ["спина", "поясниц"],
        "горло": ["горл", "ангин"],
        "температура": ["температур", "жар", "38", "39"],
        "кашель": ["кашел", "кашл"],
        "насморк": ["насморк", "сопл", "заложен"]
    }
    for topic in topic_words:
        for word in topic_words[topic]:
            if word in t:
                topics.append(topic)
                break
    return topics

# проверка опасных симптомов
def get_red_flag(text, age):
    t = fix_typos(text)
    if ("температур" in t or "жар" in t) and ("кашел" in t or "кашл" in t):
        if "одышк" in t or "тяжело дышат" in t or "нехват" in t or "не хватает" in t:
            return "Подозрение на пневмонию! Срочно к врачу!"
    if "потер" in t and "сознан" in t:
        return "Потеря сознания"
    if "обморок" in t:
        return "Обморок"
    if "не дышит" in t or "нет пульса" in t:
        return "Остановка дыхания или пульса"
    if "не просыпается" in t:
        return "Ребенок не просыпается"
    if "перекосило" in t or ("речь" in t and ("нарушилась" in t or "смазан" in t)):
        return "Признаки инсульта"
    if "онем" in t and ("рук" in t or "ног" in t or "лиц" in t):
        return "Онемение (риск инсульта)"
    if "бол" in t and ("сердц" in t or "груд" in t):
        return "Боль в сердце/груди"
    if ("нехват" in t or "не хватает" in t) and ("воздух" in t or "дыш" in t):
        return "Нехватка воздуха"
    if "посин" in t and "губ" in t:
        return "Посинение губ"
    if "отек" in t and ("горл" in t or "язык" in t):
        return "Отек горла"
    if "анафилакс" in t:
        return "Анафилактический шок"
    if "судорог" in t or "припадок" in t or "эпилеп" in t:
        return "Судороги"
    if "кровотечение" in t or "не останавливается" in t:
        return "Кровотечение"
    if "кров" in t and ("рвот" in t or "рвет" in t or "кашл" in t or "стул" in t or "моч" in t):
        return "Кровь в выделениях"
    if "черн" in t and "стул" in t:
        return "Черный стул (признак кровотечения)"
    if "спутан" in t:
        return "Спутанность сознания"
    if "давление" in t and ("180" in t or "185" in t or "190" in t or "200" in t):
        return "Критически высокое давление"
    if "сильнейш" in t and "голов" in t:
        return "Внезапная сильнейшая головная боль"
    if "внезапная" in t and "голов" in t:
        return "Внезапная сильнейшая головная боль"
    if "не сбивается" in t:
        return "Температура не сбивается"
    if "втягива" in t:
        return "У ребенка затруднено дыхание"
    if "аппендиц" in t:
        return "Подозрение на аппендицит"
    if "живот" in t and "прав" in t and ("низ" in t or "бок" in t):
        return "Подозрение на аппендицит"
    if "живот" in t and ("как нож" in t or "невыносим" in t or "твердый" in t):
        return "Острые боли в животе"
    if age is not None and age < 5:
        if "температур" in t and ("39" in t or "40" in t):
            return "Очень высокая температура у ребенка!"
        if "сыпь" in t and "температур" in t:
            return "Сыпь с температурой у ребенка!"
    if age is not None and age <= 0:
        if "температур" in t:
            return "Температура у новорожденного!"
    return None

# главная функция модуля: на вход текст жалобы, пол и возраст,
# на выходе 3 специальности с уверенностью и отметка "срочно"
def check_patient(vectorizer, model, text, gender=None, age=None, history=""):
    result = {}
    result["urgent"] = False
    result["flag"] = ""
    result["specialties"] = []

    flag = get_red_flag(text, age)
    if flag is not None:
        result["urgent"] = True
        result["flag"] = flag
        result["specialties"].append({"doctor": "Скорая помощь (103/112)", "confidence": 100.0})
        return result

    full_text = (history + " " + text).strip()
    vec = vectorizer.transform([full_text])
    probs = model.predict_proba(vec)[0]

    # сортируем врачей от самого вероятного к самому невероятному
    pairs = []
    for i in range(len(model.classes_)):
        pairs.append([model.classes_[i], float(probs[i])])
    pairs.sort(key=lambda p: p[1], reverse=True)

    # дети всегда идут к педиатру
    if age is not None and 0 < age < 18:
        result["specialties"].append({"doctor": "Педиатр", "confidence": 100.0})

    for doc, prob in pairs:
        if len(result["specialties"]) >= 3:
            break
        if prob <= 0.15:
            continue
        if doc == "Гинеколог" and gender == "Мужской":
            continue
        if age is not None and 0 < age < 18 and doc == "Терапевт":
            continue
        already = False
        for s in result["specialties"]:
            if s["doctor"] == doc:
                already = True
        if already:
            continue
        result["specialties"].append({"doctor": doc, "confidence": round(prob * 100, 1)})

    if len(result["specialties"]) == 0:
        result["specialties"].append({"doctor": "Терапевт", "confidence": 0.0})
    return result

# просто топ-3 врача по вероятностям, без правил.
# Нужно для честной оценки качества моделей (evaluate и compare)
def predict_top(vectorizer, model, text, n=3):
    vec = vectorizer.transform([text])
    probs = model.predict_proba(vec)[0]
    pairs = []
    for i in range(len(model.classes_)):
        pairs.append([model.classes_[i], float(probs[i])])
    pairs.sort(key=lambda p: p[1], reverse=True)
    docs = []
    for doc, prob in pairs:
        docs.append(doc)
        if len(docs) >= n:
            break
    return docs
