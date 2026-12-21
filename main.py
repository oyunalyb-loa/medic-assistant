import joblib
import os
from datetime import datetime, timedelta
from catboost import CatBoostClassifier
from fpdf import FPDF
import flet as ft
from knowledge_base import KNOWLEDGE, EXPLANATIONS, get_empathy
from triage import fix_typos, get_gender, get_age, get_topics, check_patient
from red_flags_ext import get_red_flag
from llm_texts import generate_text
from fast_route import fast_route

# цвета интерфейса
BG = "#F3F4F6"
SURFACE = "#FFFFFF"
PRIMARY = "#0F766E"
SUCCESS = "#16A34A"
DANGER = "#DC2626"
TEXT = "#1F2937"
MUTED = "#6B7280"

# ассистент не называет лекарства - эта строка добавляется в каждый ответ
NO_MEDS_LINE = "Подобрать лечение может только врач после осмотра - не принимайте лекарства без назначения."

# слова, по которым понимаем, что пациент просит лекарства
PILL_WORDS = ["таблет", "лекарств", "выпить", "препарат", "что принять"]

# симптомы, из-за которых у женщины спрашиваем про цикл
PREG_SYMPTOMS = ["живот", "тошнит", "тошнота", "сонлив", "задержк"]


# создание pdf-направления
def make_pdf(patient, symptoms, doctor, date, time):
    pdf = FPDF()
    pdf.add_page()
    font_path = "C:/Windows/Fonts/arial.ttf"
    if os.path.exists(font_path):
        pdf.add_font("Arial", "", font_path)
        pdf.set_font("Arial", size=14)
    else:
        pdf.set_font("helvetica", size=14)
    pdf.set_font_size(18)
    pdf.cell(0, 10, txt="НАПРАВЛЕНИЕ", align="C")
    pdf.ln(10)
    pdf.set_font_size(14)
    pdf.cell(0, 10, txt="Пациент: " + patient)
    pdf.ln(10)
    pdf.cell(0, 10, txt="Специальность: " + doctor)
    pdf.ln(10)
    pdf.cell(0, 10, txt="Дата: " + date + " в " + time)
    pdf.ln(10)
    pdf.multi_cell(0, 10, txt="Жалобы: " + symptoms)
    path = os.path.join(os.getcwd(), "napravlenie.pdf")
    pdf.output(path)
    return path


class Assistant:
    def __init__(self, page, vectorizer, model):
        self.page = page
        self.vectorizer = vectorizer
        self.model = model
        self.gender = ""        # пол пациента
        self.age = None         # возраст, пока не назван - None
        self.specs = []         # подобранные врачи
        self.history = []       # все сообщения пациента
        self.wait_preg = False  # ждем ответ про задержку цикла
        self.wait_cycle = False # ждем ответ про месячные у девочки
        self.thinking = None    # индикатор "Думаю..."
        self.chat = ft.ListView(expand=True, spacing=15, padding=20, auto_scroll=True)
        self.input = ft.TextField(hint_text="Опишите симптомы...", border=None, expand=True, multiline=True)
        self.book_btn = ft.Button("Записаться к врачу", bgcolor=SUCCESS, color="white", visible=False)
        self.input.on_submit = self.on_send
        self.book_btn.on_click = self.show_doctors

    # убираем индикатор "Думаю...", когда готов ответ
    def hide_thinking(self):
        if self.thinking is not None and self.thinking in self.chat.controls:
            self.chat.controls.remove(self.thinking)
        self.thinking = None

    # показываем индикатор "Думаю..."
    def show_thinking(self):
        self.hide_thinking()
        ring = ft.ProgressRing(width=16, height=16, color=PRIMARY)
        bubble = ft.Container(content=ft.Row([ring, ft.Text("Думаю...")]),
                              bgcolor=SURFACE, padding=15, border_radius=10, width=550)
        avatar = ft.CircleAvatar(content=ft.Icon(ft.Icons.SUPPORT_AGENT, color="white"),
                                 bgcolor=PRIMARY, radius=18)
        self.thinking = ft.Row([avatar, bubble], spacing=10)
        self.chat.controls.append(self.thinking)
        self.page.update()

    # добавление сообщения в чат
    def add_msg(self, text, user=False):
        self.hide_thinking()
        bg = SURFACE
        color = TEXT
        border = None
        if user:
            bg = "#E0F2FE"
        if "ВНИМАНИЕ" in text:
            bg = "#FEE2E2"
            color = DANGER
            border = ft.Border.all(2, DANGER)
        bubble = ft.Container(content=ft.Text(text, size=15, color=color),
                              bgcolor=bg, padding=15, border_radius=10, width=550,
                              border=border)
        if user:
            row = ft.Row([bubble], alignment="end")
        else:
            avatar = ft.CircleAvatar(content=ft.Icon(ft.Icons.SUPPORT_AGENT, color="white"),
                                     bgcolor=PRIMARY, radius=18)
            row = ft.Row([avatar, bubble], spacing=10)
        self.chat.controls.append(row)
        self.page.update()

    def on_send(self, e=None):
        text = self.input.value
        if text:
            self.process_text(text)

    # проверяем, просит ли пациент лекарства
    def asks_pills(self, text):
        for word in PILL_WORDS:
            if word in text:
                return True
        return False

    # основная обработка сообщения
    def process_text(self, text):
        text = text.strip()
        if not text:
            return
        self.input.value = ""
        self.add_msg(text, user=True)
        self.show_thinking()
        fixed = fix_typos(text)

        # запоминаем пол и возраст, если пользователь их назвал
        gender = get_gender(fixed)
        if gender:
            self.gender = gender
        age = get_age(fixed)
        if age is not None:
            self.age = age

        # ждали ответ про месячные у девочки-подростка
        if self.wait_cycle:
            self.wait_cycle = False
            if "да" in fixed or "идут" in fixed:
                self.add_msg("Понял вас! Если месячные идут по графику, то, скорее всего, это обычные спазмы. "
                             "Если боль сильная или не проходит — обратитесь к Гинекологу.")
            else:
                self.add_msg("Спасибо, что уточнили. Если месячных нет, а живот болит — "
                             "рекомендую обратиться к Гинекологу или Терапевту.")
            self.book_btn.visible = True
            self.page.update()
            return

        # ждали ответ про задержку цикла
        if self.wait_preg:
            self.wait_preg = False
            if "да" in fixed or "есть" in fixed or "были" in fixed:
                self.add_msg("Понял вас! С учётом задержки цикла, вам необходимо обратиться к Гинекологу.")
                self.specs = ["Гинеколог"]
            else:
                self.add_msg("Спасибо, что уточнили. Рекомендую обратиться к Терапевту.")
                self.specs = ["Терапевт"]
            self.book_btn.visible = True
            self.page.update()
            return

        # красный флаг - экстренный протокол (важнее всего остального)
        flag = get_red_flag(fixed, self.age)
        if flag:
            self.add_msg("ВНИМАНИЕ! Обнаружен опасный симптом: " + flag +
                         "\nПожалуйста, НЕМЕДЛЕННО вызовите скорую (103/112)!")
            return

        # запрос о лекарствах - отказ и направление к врачу
        if self.asks_pills(fixed):
            prev = " ".join(self.history)
            # сначала прямые маршруты по типовым жалобам, потом классификатор
            quick = fast_route(fixed)
            docs = []
            self.specs = []
            if quick is not None:
                docs.append(quick)
                self.specs.append(quick)
            else:
                result = check_patient(self.vectorizer, self.model, prev + " " + fixed, self.gender, self.age)
                for s in result["specialties"]:
                    docs.append(s["doctor"])
                    self.specs.append(s["doctor"])
            if not docs:
                docs = ["Терапевта"]
            self.add_msg("Я не врач и не могу советовать таблетки. Без осмотра врача лекарства могут навредить.\n\n"
                         "По вашей жалобе лучше обратиться к: " + ", ".join(docs) + ".\n\n"
                         "Если стало совсем плохо — вызовите скорую (103/112).")
            self.book_btn.visible = True
            self.page.update()
            return

        # если пол не назван - просим уточнить
        if self.gender == "":
            self.history.append(fixed)
            self.add_msg("Уточните, пожалуйста, ваш пол (Мужской/Женский).")
            return

        # уточняющие вопросы про цикл у женщин
        if self.gender == "Женский" and self.age is not None:
            has_preg_symp = False
            for word in PREG_SYMPTOMS:
                if word in fixed:
                    has_preg_symp = True
            if has_preg_symp:
                if self.age >= 16:
                    self.wait_preg = True
                    self.add_msg("Уточните, когда у вас были последние месячные? Есть ли задержка? (Напишите Да или Нет)")
                    return
                elif self.age >= 10:
                    self.wait_cycle = True
                    self.add_msg("Скажите, а месячные у вас уже начались? Они идут прямо сейчас? (Напишите Да или Нет)")
                    return

        # подбор врачей: сначала прямые маршруты, потом классификатор
        prev = " ".join(self.history)
        quick = fast_route(fixed)
        self.specs = []
        if quick is not None:
            self.specs.append(quick)
        else:
            result = check_patient(self.vectorizer, self.model, prev + " " + fixed, self.gender, self.age)
            for s in result["specialties"]:
                self.specs.append(s["doctor"])
        self.history.append(fixed)
        topics = get_topics(fixed)

        if len(topics) > 0:
            # по главному симптому даем справку из базы знаний (без советов о лекарствах)
            main_topic = topics[0]
            if main_topic in KNOWLEDGE:
                k = KNOWLEDGE[main_topic]
                answer = ""
                if "empathy" in k:
                    answer = answer + get_empathy(main_topic) + "\n\n"
                if "danger" in k:
                    answer = answer + k["danger"] + "\n\n"
                answer = answer + NO_MEDS_LINE + "\n\n"
                if "follow_up" in k:
                    answer = answer + k["follow_up"] + "\n\n"
                if "question" in k:
                    answer = answer + k["question"]
                self.add_msg(answer)
            else:
                self.add_msg("Симптом '" + main_topic + "' требует внимания. Рекомендую обратиться к врачу.\n\n"
                             + NO_MEDS_LINE)
            if len(topics) > 1:
                self.add_msg("Также вы упомянули '" + ", ".join(topics[1:]) + "'. Это может быть связано.")
            # рекомендацию формулирует языковая модель (или шаблон, если Ollama не запущена)
            self.add_msg(generate_text(self.specs[0]))
        else:
            spec = self.specs[0]
            explanation = EXPLANATIONS.get(spec, "на основе ваших жалоб")
            self.add_msg("Понимаю вас. Рекомендован: " + ", ".join(self.specs) +
                         "\n\nЭто связано с тем, что " + explanation +
                         "\n\n" + NO_MEDS_LINE + "\n\nЕсть ещё жалобы?")
        self.book_btn.visible = True
        self.page.update()

    # сброс к началу
    def reset(self, e=None):
        self.chat.controls.clear()
        self.thinking = None
        self.gender = ""
        self.age = None
        self.specs = []
        self.history = []
        self.wait_preg = False
        self.wait_cycle = False
        self.book_btn.visible = False
        self.add_msg("Здравствуйте! Я ваш медицинский ассистент.\n\n"
                     "Укажите ваш пол (Мужской/Женский) и возраст, а затем опишите симптомы.")

    # экран выбора врача
    def show_doctors(self, e=None):
        self.chat.controls.clear()
        self.thinking = None
        self.book_btn.visible = False
        self.chat.controls.append(ft.Row([ft.IconButton(icon=ft.Icons.ARROW_BACK, on_click=self.reset)]))
        self.add_msg("Выберите врача:")
        for spec in self.specs:
            btn = ft.Button("Выбрать", bgcolor=PRIMARY, color="white")
            # запоминаем, какого врача выбрали, через небольшой класс-помощник
            helper = DoctorButton(self, spec)
            btn.on_click = helper.click
            card = ft.Container(
                content=ft.Row([ft.Icon(ft.Icons.LOCAL_HOSPITAL, color=PRIMARY),
                                ft.Column([ft.Text(spec, weight="bold")], expand=True), btn]),
                bgcolor=SURFACE, padding=15, border_radius=10, width=550)
            self.chat.controls.append(card)
        self.page.update()

    # экран выбора даты и времени
    def show_schedule(self, doc):
        self.chat.controls.clear()
        self.chat.controls.append(ft.Row([ft.IconButton(icon=ft.Icons.ARROW_BACK, on_click=self.show_doctors)]))
        dates = []
        for i in range(1, 4):
            day = datetime.now() + timedelta(days=i)
            dates.append(day.strftime("%d.%m.%Y"))
        options_date = []
        for d in dates:
            options_date.append(ft.dropdown.Option(d))
        options_time = []
        for t in ["09:00", "10:30", "14:00"]:
            options_time.append(ft.dropdown.Option(t))
        date_dd = ft.Dropdown(label="Дата", options=options_date, width=200)
        time_dd = ft.Dropdown(label="Время", options=options_time, width=200)
        confirm = ConfirmButton(self, doc, date_dd, time_dd)
        btn = ft.Button("Подтвердить", bgcolor=SUCCESS, color="white", on_click=confirm.click, width=300)
        content = ft.Column([
            ft.Icon(ft.Icons.MEDICAL_SERVICES, color=PRIMARY, size=60),
            ft.Text(doc, size=28, weight="bold", color=PRIMARY),
            ft.Row([date_dd, time_dd], alignment="center"),
            btn
        ], horizontal_alignment="center", spacing=15)
        self.chat.controls.append(ft.Container(content=content, bgcolor=SURFACE, padding=20,
                                               border_radius=15, width=550))
        self.page.update()

    # экран успеха и скачивание pdf
    def show_success(self, doc, date, time):
        self.chat.controls.clear()
        download = DownloadButton(self, doc, date, time)
        content = ft.Column([
            ft.Icon(ft.Icons.CHECK_CIRCLE, color=SUCCESS, size=80),
            ft.Text("Вы записаны к " + doc, size=20, weight="bold"),
            ft.Text("Дата: " + date + " в " + time, size=16, color=MUTED),
            ft.Button("Скачать направление", bgcolor=PRIMARY, color="white", on_click=download.click),
            ft.Button("На главную", bgcolor=SURFACE, color=TEXT, on_click=self.reset)
        ], horizontal_alignment="center", spacing=15)
        self.chat.controls.append(ft.Container(content=content, padding=50))
        self.page.update()


# помощники для кнопок: держат нужные данные и передают их методам ассистента
class DoctorButton:
    def __init__(self, assistant, spec):
        self.assistant = assistant
        self.spec = spec

    def click(self, e=None):
        self.assistant.show_schedule(self.spec)


class ConfirmButton:
    def __init__(self, assistant, doc, date_dd, time_dd):
        self.assistant = assistant
        self.doc = doc
        self.date_dd = date_dd
        self.time_dd = time_dd

    def click(self, e=None):
        if not self.date_dd.value or not self.time_dd.value:
            self.assistant.add_msg("Выберите дату и время.")
            return
        self.assistant.show_success(self.doc, self.date_dd.value, self.time_dd.value)


class DownloadButton:
    def __init__(self, assistant, doc, date, time):
        self.assistant = assistant
        self.doc = doc
        self.date = date
        self.time = time

    def click(self, e=None):
        path = make_pdf("Пациент", " ".join(self.assistant.history), self.doc, self.date, self.time)
        if os.name == "nt":
            os.startfile(path)
        else:
            self.assistant.page.launch_url("file:///" + path)
        self.assistant.add_msg("Файл сохранен: " + path)


# запуск приложения
def main(page: ft.Page):
    page.title = "Медик Ассистент"
    page.bgcolor = BG
    page.window_width = 1000
    page.window_height = 850
    try:
        vec = joblib.load("tfidf_vectorizer.pkl")
        mod = CatBoostClassifier()
        mod.load_model("catboost_model.cbm")
    except Exception:
        page.add(ft.Text("Ошибка загрузки модели.\nСначала запустите: python train_catboost.py",
                         color=DANGER))
        return
    assistant = Assistant(page, vec, mod)
    sidebar = ft.Container(content=ft.Column([
        ft.Row([ft.Icon(ft.Icons.HEALTH_AND_SAFETY, color="white"),
                ft.Text("Медик Ассистент", color="white", weight="bold")]),
        ft.Divider(color="white24"),
    ]), bgcolor=PRIMARY, width=240, padding=20)
    header = ft.Container(content=ft.Row([ft.Text("Консультация", size=20, weight="bold"),
                                          ft.IconButton(icon=ft.Icons.REFRESH, on_click=assistant.reset)]),
                          padding=10, bgcolor=SURFACE)
    input_box = ft.Container(content=ft.Row([assistant.input,
                                             ft.IconButton(icon=ft.Icons.SEND, on_click=assistant.on_send)]),
                             bgcolor=SURFACE, border_radius=10, padding=5,
                             border=ft.Border.all(1, "#E5E7EB"))
    bottom = ft.Container(content=ft.Column([ft.Row([assistant.book_btn], alignment="center"), input_box]),
                          padding=20, bgcolor=SURFACE)
    main_area = ft.Column([header, ft.Container(content=assistant.chat, expand=True), bottom], expand=True)
    page.add(ft.Row([sidebar, main_area], expand=True))
    assistant.reset()


ft.run(main)
