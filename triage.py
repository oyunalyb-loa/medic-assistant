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
# проверка опасных симптомов
def get_red_flag(text, age):
    t = fix_typos(text)
    # пневмония: жар или температура + кашель + трудное дыхание
    if ("температур" in t or "жар" in t) and ("кашел" in t or "кашл" in t):
        if ("одышк" in t or "тяжело дышат" in t or "нехват" in t or "не хватает" in t
                or "дыхание частое" in t or "хрип" in t or "затрудненное дыхание" in t
                or "трудно дышать" in t):
            return "Подозрение на пневмонию! Срочно к врачу!"
    # потеря сознания
    if ("потер" in t and "сознан" in t) or "без сознания" in t or "не отвечает" in t or "не реагирует" in t:
        return "Потеря сознания"
    if "обморок" in t or "упал в обморок" in t or "потемнело в глазах" in t:
        return "Обморок"
    # остановка дыхания и пульса, удушье
    if "не дышит" in t or "нет пульса" in t or "остановилось дыхание" in t or "дыхание пропало" in t:
        return "Остановка дыхания или пульса"
    if "задыхаюсь" in t or "задыхается" in t or "удушье" in t or "не могу дышать" in t or "захлебнул" in t:
        return "Удушье"
    if "не просыпается" in t:
        return "Ребенок не просыпается"
    # инсульт: перекос лица, нарушенная речь, онемение половины тела
    if ("перекосил" in t or "перекошено" in t
            or ("речь" in t and ("нарушилась" in t or "смазан" in t or "невнятн" in t))
            or "не слушается рука" in t or "не слушается нога" in t
            or "парализова" in t or "парализовал" in t
            or ("онем" in t and ("рук" in t or "ног" in t or "лиц" in t))):
        return "Признаки инсульта"
    # грудь и сердце: боль, давление, сжатие
    if (("бол" in t or "давит" in t or "жмет" in t or "жмёт" in t
            or "сжимает" in t or "теснит" in t or "жжет" in t or "жжёт" in t
            or "жжение" in t or "покалывает" in t or "колет" in t)
            and ("сердц" in t or "груд" in t)):
        return "Боль или давление в сердце/груди"
    if ("нехват" in t or "не хватает" in t or "одышк" in t) and ("воздух" in t or "дыш" in t):
        return "Нехватка воздуха"
    if "посин" in t and ("губ" in t or "кожа" in t or "пальц" in t):
        return "Посинение губ или кожи"
    # отек горла и анафилаксия
    if ("отек" in t or "отёк" in t or "распухло" in t) and ("горл" in t or "язык" in t or "лицо" in t):
        return "Отек горла/лица"
    if "не может глотать" in t or "не могу глотать" in t:
        return "Невозможность глотать"
    if "анафилак" in t or "квинке" in t:
        return "Анафилактический шок"
    if ("аллерг" in t or "аллергия" in t) and ("отек" in t or "отёк" in t or "распухл" in t):
        return "Сильная аллергическая реакция"
    # судороги
    if ("судорог" in t or "припадок" in t or "эпилеп" in t or "конвульс" in t
            or "трясет" in t or "трясёт" in t):
        return "Судороги"
    # кровотечения
    if ("кровотечение" in t or "кровоточит" in t or "не останавливается" in t
            or ("кров" in t and ("рана" in t or "порез" in t))):
        return "Кровотечение"
    if "кров" in t and ("рвот" in t or "рвет" in t or "кашл" in t or "стул" in t
            or "моч" in t or "изо рта" in t or "из заднего" in t):
        return "Кровь в выделениях"
    if "черн" in t and ("стул" in t or "кал" in t):
        return "Черный стул (признак кровотечения)"
    # сознание и давление
    if "спутан" in t or "галлюцинац" in t:
        return "Спутанность сознания"
    if "давление" in t and ("180" in t or "185" in t or "190" in t or "200" in t
            or "220" in t or "240" in t or "криз" in t):
        return "Критически высокое давление"
    # внезапная сильнейшая головная боль
    if ("внезапн" in t or "сильнейш" in t or "разрывается" in t or "гром среди" in t) and "голов" in t:
        return "Внезапная сильнейшая головная боль"
    # температура не сбивается
    if ("не сбивается" in t or "не сбил" in t or "не снижается" in t) and ("температур" in t or "жар" in t):
        return "Температура не сбивается"
    # ребенок: затрудненное дыхание
    if "втягива" in t or ("ребен" in t and "задыха" in t):
        return "У ребенка затруднено дыхание"
    # острый живот
    if "аппендиц" in t:
        return "Подозрение на аппендицит"
    if "живот" in t and "прав" in t and ("низ" in t or "бок" in t):
        return "Подозрение на аппендицит"
    if "живот" in t and ("как нож" in t or "невыносим" in t or "твердый" in t or "доскообраз" in t
            or "не касаюсь" in t or "нельзя трогать" in t):
        return "Острые боли в животе"
    if "рвот" in t and ("зелен" in t or "не прекращается" in t or "не прекращ" in t):
        return "Рвота опасного вида или неукротимая рвота"
    # травма головы
    if ("удар головой" in t or "травм" in t and "голов" in t) and ("рвот" in t or "потер" in t or "сознан" in t):
        return "Травма головы с тревожными признаками"
    # дети до 5 лет
    if age is not None and age < 5:
        if "температур" in t and ("39" in t or "40" in t):
            return "Очень высокая температура у ребенка!"
        if "сыпь" in t and "температур" in t:
            return "Сыпь с температурой у ребенка!"
    # новорожденные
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
