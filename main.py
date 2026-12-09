import flet as ft
import asyncio
import joblib
import os
from datetime import datetime, timedelta
from catboost import CatBoostClassifier
from fpdf import FPDF
from knowledge_base import KNOWLEDGE, EXPLANATIONS, get_empathy
from triage import fix_typos, get_gender, get_age, get_topics, get_red_flag, check_patient
from llm_texts import generate_text

# цвета интерфейса
BG = "#F3F4F6"
SURFACE = "#FFFFFF"
PRIMARY = "#0F766E"
SUCCESS = "#16A34A"
DANGER = "#DC2626"
TEXT = "#1F2937"
MUTED = "#6B7280"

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
    pdf.cell(0, 10, txt="НАПРАВЛЕНИЕ", new_x="LMARGIN", new_y="NEXT", align='C')
    pdf.ln(10)
    pdf.set_font_size(14)
    pdf.cell(0, 10, txt="Пациент: " + patient, new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 10, txt="Специальность: " + doctor, new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 10, txt="Дата: " + date + " в " + time, new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(0, 10, txt="Жалобы: " + symptoms)
    path = os.path.join(os.getcwd(), "napravlenie.pdf")
    pdf.output(path)
    return path

# главный класс: интерфейс чата
class Assistant:
    def __init__(self, page, vectorizer, model):
        self.page = page
        self.vectorizer = vectorizer
        self.model = model
        self.gender = ""
        self.age = None          # пока пользователь не назвал возраст - None
        self.specs = []
        self.history = []        # что уже писал пациент
        self.asked_topics = []
        self.wait_preg = False   # ждем ответ про задержку цикла
        self.wait_cycle = False  # ждем ответ про месячные у девочки
        self.chat = ft.ListView(expand=True, spacing=15, padding=20, auto_scroll=True)
        self.input = ft.TextField(hint_text="Опишите симптомы...", border=None, expand=True, multiline=True)
        self.book_btn = ft.Button("Записаться к врачу", bgcolor=SUCCESS, color="white", visible=False)
        self.input.on_submit = self.on_send
        self.book_btn.on_click = self.show_doctors

    # добавление сообщения в чат
    def add_msg(self, text, user=False, loading=False):
        if user:
            t = ft.Text(text, size=15, color=TEXT)
            b = ft.Container(content=t, bgcolor="#E0F2FE", padding=15, border_radius=10, width=550)
            r = ft.Row([b], alignment="end")
        else:
            if loading:
                c = ft.Row([ft.ProgressRing(width=16, height=16, color=PRIMARY), ft.Text("Думаю...")])
                b = ft.Container(content=c, bgcolor=SURFACE, padding=15, border_radius=10, width=550)
                a = ft.CircleAvatar(content=ft.Icon(ft.Icons.SUPPORT_AGENT, color="white"), bgcolor=PRIMARY, radius=18)
                r = ft.Row([a, b], spacing=10)
            else:
                is_danger = "ВНИМАНИЕ" in text
                if is_danger:
                    t = ft.Text(text, size=15, color=DANGER)
                    b = ft.Container(content=t, bgcolor="#FEE2E2", padding=15, border_radius=10,
                                     width=550, border=ft.Border.all(2, DANGER))
                else:
                    t = ft.Text(text, size=15, color=TEXT)
                    b = ft.Container(content=t, bgcolor=SURFACE, padding=15, border_radius=10, width=550)
                a = ft.CircleAvatar(content=ft.Icon(ft.Icons.SUPPORT_AGENT, color="white"), bgcolor=PRIMARY, radius=18)
                r = ft.Row([a, b], spacing=10)
        self.chat.controls.append(r)
        self.page.update()

    def on_send(self, e=None):
        text = self.input.value
        if not text:
            return
        self.page.run_task(self.process_text, text)

    # основная обработка сообщения
    async def process_text(self, text):
        if not text.strip():
            return
        self.input.value = ""
        self.page.update()
        self.add_msg(text, user=True)
        self.add_msg("", loading=True)
        await asyncio.sleep(0.6)
        self.chat.controls.pop()
        fixed = fix_typos(text)

        # запоминаем пол и возраст, если пользователь их назвал
        g = get_gender(fixed)
        if g:
            self.gender = g
        a = get_age(fixed)
        if a is not None:
            self.age = a

        # ожидание ответа про месячные у девочки-подростка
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

        # ожидание ответа про задержку цикла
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

        # красный флаг - экстренный протокол
        flag = get_red_flag(fixed, self.age)
        if flag:
            self.add_msg("🚨 ВНИМАНИЕ! Обнаружен опасный симптом: " + flag +
                         "\nПожалуйста, НЕМЕДЛЕННО вызовите скорую (103/112)!")
            self.page.update()
            return

        # вопрос про таблетки - отказ и направление к врачу, без советов о лекарствах
        asks_pills = False
        pill_words = ["таблет", "лекарств", "выпить", "препарат", "что принять"]
        for w in pill_words:
            if w in fixed:
                asks_pills = True
        if asks_pills:
            prev = " ".join(self.history)
            result = check_patient(self.vectorizer, self.model, prev + " " + fixed, self.gender, self.age)
            docs = []
            self.specs = []
            for s in result["specialties"]:
                docs.append(s["doctor"])
                self.specs.append(s["doctor"])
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
            self.page.update()
            return

        # уточняющие вопросы про цикл у женщин
        if self.gender == "Женский":
            has_preg_symp = False
            if "живот" in fixed:
                has_preg_symp = True
            if "тошнит" in fixed or "тошнота" in fixed:
                has_preg_symp = True
            if "сонлив" in fixed:
                has_preg_symp = True
            if "задержк" in fixed:
                has_preg_symp = True

            if has_preg_symp and self.age is not None:
                if self.age >= 16:
                    self.wait_preg = True
                    self.add_msg("Уточните, когда у вас были последние месячные? Есть ли задержка? (Напишите Да или Нет)")
                    self.page.update()
                    return
                elif self.age >= 10:
                    self.wait_cycle = True
                    self.add_msg("Скажите, а месячные у вас уже начались? Они идут прямо сейчас? (Напишите Да или Нет)")
                    self.page.update()
                    return

        # подбор врачей через модуль
        prev = " ".join(self.history)
        result = check_patient(self.vectorizer, self.model, prev + " " + fixed, self.gender, self.age)
        self.specs = []
        for s in result["specialties"]:
            self.specs.append(s["doctor"])
        self.history.append(fixed)
        topics = get_topics(fixed)

        if len(topics) > 0:
            # по главному симптому даем справку из базы знаний
            main = topics[0]
            self.asked_topics.append(main)
            if main in KNOWLEDGE:
                k = KNOWLEDGE[main]
                ans = ""
                if "empathy" in k:
                    ans += get_empathy(main) + "\n\n"
                if "danger" in k:
                    ans += k["danger"] + "\n\n"
                if "actions" in k:
                    ans += k["actions"] + "\n\n"
                if "follow_up" in k:
                    ans += k["follow_up"] + "\n\n"
                if "question" in k:
                    ans += k["question"]
                self.add_msg(ans)
            else:
                self.add_msg("Симптом '" + main + "' требует внимания. Рекомендую обратиться к врачу.")
            if len(topics) > 1:
                self.add_msg("Также вы упомянули '" + ", ".join(topics[1:]) + "'. Это может быть связано.")
            # формулировку рекомендации пишет языковая модель (или шаблон, если Ollama не запущена)
            self.add_msg(await asyncio.to_thread(generate_text, self.specs[0]))
        else:
            spec = self.specs[0]
            expl = EXPLANATIONS.get(spec, "на основе ваших жалоб")
            self.add_msg("Понимаю вас. Рекомендован: " + ", ".join(self.specs) +
                         "\n\nЭто связано с тем, что " + expl + "\n\nЕсть ещё жалобы?")
        self.book_btn.visible = True
        self.page.update()

    # сброс к началу
    def reset(self, e=None):
        self.chat.controls.clear()
        self.gender = ""
        self.age = None
        self.specs = []
        self.history = []
        self.asked_topics = []
        self.wait_preg = False
        self.wait_cycle = False
        self.book_btn.visible = False
        self.add_msg("Здравствуйте! Я ваш медицинский ассистент.\n\n"
                     "Укажите ваш пол (Мужской/Женский) и возраст, а затем опишите симптомы.")

    # экран выбора врача
    def show_doctors(self, e=None):
        self.chat.controls.clear()
        self.book_btn.visible = False
        self.chat.controls.append(ft.Row([ft.IconButton(icon=ft.Icons.ARROW_BACK, on_click=self.reset)]))
        self.add_msg("Выберите врача:")
        for spec in self.specs:
            btn = ft.Button("Выбрать", bgcolor=PRIMARY, color="white",
                            on_click=lambda e, s=spec: self.show_schedule(s))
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
            d = datetime.now() + timedelta(days=i)
            dates.append(d.strftime("%d.%m.%Y"))
        date_dd = ft.Dropdown(label="Дата", options=[ft.dropdown.Option(d) for d in dates], width=200)
        time_dd = ft.Dropdown(label="Время",
                              options=[ft.dropdown.Option(t) for t in ["09:00", "10:30", "14:00"]], width=200)

        def confirm(e):
            if not date_dd.value or not time_dd.value:
                self.add_msg("Выберите дату и время.")
                return
            self.show_success(doc, date_dd.value, time_dd.value)

        btn = ft.Button("Подтвердить", bgcolor=SUCCESS, color="white", on_click=confirm, width=300)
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

        def download(e):
            path = make_pdf("Пациент", " ".join(self.history), doc, date, time)
            if os.name == 'nt':
                os.startfile(path)
            else:
                self.page.launch_url("file:///" + path)
            self.add_msg("Файл сохранен: " + path)

        content = ft.Column([
            ft.Icon(ft.Icons.CHECK_CIRCLE, color=SUCCESS, size=80),
            ft.Text("Вы записаны к " + doc, size=20, weight="bold"),
            ft.Text("Дата: " + date + " в " + time, size=16, color=MUTED),
            ft.Button("Скачать направление", bgcolor=PRIMARY, color="white", on_click=download),
            ft.Button("На главную", bgcolor=SURFACE, color=TEXT, on_click=self.reset)
        ], horizontal_alignment="center", spacing=15)
        self.chat.controls.append(ft.Container(content=content, padding=50))
        self.page.update()

# запуск приложения
def main(page: ft.Page):
    page.title = "Медик Ассистент"
    page.bgcolor = BG
    page.window_width = 1000
    page.window_height = 850
    try:
        vec = joblib.load('tfidf_vectorizer.pkl')
        mod = CatBoostClassifier()
        mod.load_model('catboost_model.cbm')
    except Exception as e:
        page.add(ft.Text("Ошибка загрузки модели: " + str(e) +
                         "\nСначала запустите: python train_catboost.py", color=DANGER))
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

if __name__ == "__main__":
    ft.run(main)
