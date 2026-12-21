# универсальный интерфейс маршрутизации: одна функция для внешних продуктов
import joblib
from catboost import CatBoostClassifier
from fast_route import fast_route
from triage import get_red_flag, check_patient

_model = None
_vec = None

def _load():
    global _model, _vec
    if _model is None:
        _vec = joblib.load("tfidf_vectorizer.pkl")
        _model = CatBoostClassifier()
        _model.load_model("catboost_model.cbm")
    return _vec, _model

def route(text, gender, age):
    """На вход: текст жалобы, пол ("Мужской"/"Женский"/""), возраст (int или None).
    На выход: словарь с тремя специальностями (с уверенностью) и отметкой urgent."""
    vec, model = _load()
    urgent = bool(get_red_flag(text, age))

    doctor = fast_route(text)
    if doctor is not None:
        # типовая жалоба - уверенность не назначается, сработало правило
        return {"specialties": [{"doctor": doctor, "confidence": None},
                                {"doctor": "Терапевт", "confidence": None},
                                {"doctor": "", "confidence": None}],
                "urgent": urgent, "source": "fast_route"}

    result = check_patient(vec, model, text, gender, age)
    classes = list(model.classes_)
    probs = model.predict_proba(vec.transform([text]))[0]
    mapping = dict(zip(classes, probs))
    out = []
    for s in result.get("specialties", [])[:3]:
        out.append({"doctor": s["doctor"],
                    "confidence": round(float(mapping.get(s["doctor"], 0)), 3)})
    while len(out) < 3:
        out.append({"doctor": "", "confidence": 0.0})
    return {"specialties": out, "urgent": urgent, "source": "classifier"}

if __name__ == "__main__":
    # быстрая проверка модуля
    print(route("болит горло", "Женский", 30))
    print(route("давит в груди", "Мужской", 45))
    print(route("болит живот", "Мужской", 40))
