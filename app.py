"""Tkinter UI. All recognition runs outside the UI thread."""
import base64
import json
import queue
import threading
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2 as cv
import numpy as np

from timeline import analyse, find_in_video
from vision import Video, manual

DEMO = Path(__file__).resolve().parent / "data/videos/JXQfHDpWCs0.mp4"
INK, PAPER, ACCENT = "#182536", "#f7f8fb", "#d17723"

def stamp(t):
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:04.1f}"


def screen_cell(index, turns):
    """Map a cell index to its displayed row and column (clockwise turns)."""
    row, col = divmod(index, 8)
    for _ in range(turns % 4):
        row, col = col, 7-row
    return row, col


def source_cell(row, col, turns):
    """Inverse of screen_cell, used for the labels on the board."""
    r, c = screen_cell(row*8 + col, -turns)
    return r*8 + c


def axis_label(index, use_file):
    row, col = divmod(index, 8)
    return chr(97+col) if use_file else str(8-row)


class App:
    def __init__(self, root):
        self.root = root
        root.title("Шашки · разбор видео")
        root.geometry("1220x830")
        root.minsize(1000, 710)
        self.path = None
        self.length = 0
        self.board = None
        self.events = []
        self.pending = queue.Queue()
        self.stop = threading.Event()
        self.busy = False
        self.job_name = ""
        self.points = None
        self.preview = None
        self.preview_time = None
        self.photo = None
        self.video_origin = (0, 0)
        self.video_scale = 1
        self.start = tk.StringVar(value="0")
        self.span = tk.StringVar(value="120")
        self.fast_moves = tk.BooleanVar(value=False)
        self.info = tk.StringVar(value="Откройте видео или запустите демо.")
        self.file = tk.StringVar(value="Видео не выбрано")
        self.details = tk.StringVar(value="После анализа выберите событие в списке.")
        self.analysis_board = None
        self.rotation = 0
        self.rotation_label = tk.StringVar(value="0\u00b0")
        self.display_event = None
        self.display_show_move = True
        self.progress = tk.DoubleVar(value=0)
        self.cursor = tk.DoubleVar(value=0)
        self.cursor_label = tk.StringVar(value="00:00.0 / 00:00.0")
        self.scrub_job = None
        self.syncing_slider = False
        self.analysis_range = None
        self.build()
        root.after(100, self.poll)

    def build(self):
        shell = ttk.Frame(self.root, padding=16)
        shell.pack(expand=True, fill="both")
        ttk.Label(shell, text="Шашки / разбор партии", font=("Segoe UI", 21, "bold")).pack(anchor="w")
        ttk.Label(shell, text="Видео → доска → устойчивые позиции → список ходов").pack(anchor="w")
        bar = ttk.Frame(shell)
        bar.pack(fill="x", pady=(12, 6))
        self.buttons = []
        for label, fn in [
            ("Открыть видео", self.open_file), ("Пример: Перекрёсток", lambda: self.load(DEMO, True)),
            ("Найти доску от старта", self.auto), ("4 угла на кадре", self.pick_corners),
            ("Анализировать", self.run_analysis), ("Сохранить JSON", self.save),
        ]:
            button = ttk.Button(bar, text=label, command=fn)
            button.pack(side="left", padx=(0, 6))
            self.buttons.append(button)
        ttk.Button(bar, text="Стоп", command=self.stop.set).pack(side="right")
        cfg = ttk.Frame(shell)
        cfg.pack(fill="x", pady=(0, 8))
        for label, var in [("Старт, с", self.start), ("Длина, с (0 = до конца)", self.span)]:
            ttk.Label(cfg, text=label).pack(side="left", padx=(0, 5))
            entry = ttk.Entry(cfg, textvariable=var, width=8)
            entry.pack(side="left", padx=(0, 12))
            entry.bind("<Return>", lambda _: self.seek_start())
        ttk.Button(cfg, text="Кадр со старта", command=self.seek_start).pack(side="left")
        ttk.Button(cfg, text="Кадр → старт", command=self.use_current).pack(side="left", padx=5)
        ttk.Checkbutton(cfg, text="Быстрые ходы (10 к/с)",
                        variable=self.fast_moves).pack(side="left", padx=5)
        ttk.Label(cfg, textvariable=self.file).pack(side="right")
        ttk.Label(shell, foreground="#526276", wraplength=1100, justify="left",
                  text="Пример сразу анализирует первые 90 секунд. Поиск проверяет до 12 секунд от старта. "
                       "Если рамка неверна, перемотайте к нужному кадру и задайте 4 угла. "
                       "При смене ракурса начните новый отрезок.").pack(fill="x", pady=(0,7))
        body = ttk.Frame(shell)
        body.pack(expand=True, fill="both")
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)
        left = ttk.LabelFrame(body, text="Кадр видео", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.picture = tk.Canvas(left, height=322, bg=INK, highlightthickness=0)
        self.picture.pack(fill="x")
        self.picture.bind("<Button-1>", self.click)
        self.picture.bind("<Configure>", lambda _: self.paint_video())
        scrub = ttk.Frame(left)
        scrub.pack(fill="x", pady=(5,0))
        self.slider = ttk.Scale(scrub, variable=self.cursor, from_=0, to=1, command=self.move_slider)
        self.slider.pack(side="left", expand=True, fill="x", padx=(0,8))
        self.slider.state(["disabled"])
        self.slider.bind("<ButtonRelease-1>", self.release_slider)
        ttk.Label(scrub,textvariable=self.cursor_label,width=21).pack(side="right")
        ttk.Label(left, textvariable=self.details, wraplength=560).pack(anchor="w", pady=6)
        scrolling = ttk.Frame(left)
        scrolling.pack(expand=True, fill="both")
        self.list = tk.Listbox(scrolling, exportselection=False, height=8, font=("Consolas", 11))
        self.list.pack(side="left", expand=True, fill="both")
        self.list.bind("<<ListboxSelect>>", lambda _: self.show_event())
        sb = ttk.Scrollbar(scrolling, orient="vertical", command=self.list.yview)
        sb.pack(side="right", fill="y")
        self.list.configure(yscrollcommand=sb.set)
        side = ttk.LabelFrame(body, text="Позиция 8×8", padding=10)
        side.grid(row=0, column=1, sticky="nsew")
        orientation = ttk.Frame(side)
        orientation.pack(fill="x", pady=(0, 4))
        ttk.Button(orientation, text="Повернуть на 90° ↻",
                   command=self.rotate_board).pack(side="left")
        ttk.Label(orientation, textvariable=self.rotation_label).pack(side="right")
        self.diagram = tk.Canvas(side, width=352, height=352, bg=PAPER, highlightthickness=0)
        self.diagram.pack()
        ttk.Label(side, text="Стрелка: откуда → куда\nКрасная рамка: снятая фигура\nЖёлтая рамка без стрелки: спорное изменение",
                  justify="left").pack(anchor="w", pady=6)
        self.paint_board()
        ttk.Progressbar(shell, variable=self.progress, maximum=100).pack(fill="x", pady=(8, 3))
        ttk.Label(shell, textvariable=self.info, wraplength=950).pack(anchor="w")

    def interval(self):
        if not self.path:
            raise ValueError("Сначала выберите видео.")
        a, b = [float(v.get().replace(",", ".")) for v in (self.start, self.span)]
        if not np.isfinite(a+b) or not (0 <= a < self.length) or b < 0:
            raise ValueError("Старт должен быть внутри видео, длина не может быть отрицательной.")
        return a, min(self.length, a+b) if b else self.length

    def warn(self, e):
        self.info.set(str(e))

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("Видео", "*.mp4 *.mkv *.mov *.avi *.webm"), ("Все файлы", "*.*")])
        if path:
            self.load(Path(path))

    def load(self, path, demo=False):
        if self.busy:
            return
        try:
            with Video(path) as v:
                frame, length = v.frame(0), v.duration
        except (ValueError, cv.error) as e:
            self.warn(e)
            return
        self.path, self.length = path, length
        self.cancel_scrub()
        self.slider.configure(to=max(0.0, length-1/30))
        self.slider.state(["!disabled"])
        self.board = self.points = None
        self.start.set("0")
        self.span.set("90" if demo else "120")
        self.file.set(f"{path.name} · {stamp(length)}")
        self.events = []
        self.analysis_board = None
        self.analysis_range = None
        self.list.delete(0, "end")
        self.paint_board()
        self.details.set("Выберите отрезок, найдите доску и запустите анализ.")
        self.set_preview(frame, 0)
        self.info.set("Готово к поиску доски.")
        if demo:
            self.auto(run_after=True)

    def seek_start(self):
        if self.busy:
            return
        try:
            t, _ = self.interval()
            with Video(self.path) as v:
                self.set_preview(v.frame(t), t)
        except (ValueError, cv.error) as e:
            self.warn(e)

    def cancel_scrub(self):
        if self.scrub_job is not None:
            self.root.after_cancel(self.scrub_job)
            self.scrub_job = None

    def move_slider(self, value):
        if self.syncing_slider or not self.path or self.busy:
            return
        t = float(value)
        self.cursor_label.set(f"{stamp(t)} / {stamp(self.length)}")
        self.cancel_scrub()
        self.scrub_job = self.root.after(200, self.scrub_to, t)

    def release_slider(self, _):
        if self.path and not self.busy and self.scrub_job is not None:
            self.cancel_scrub()
            self.scrub_to(self.cursor.get())

    def scrub_to(self, t):
        self.scrub_job = None
        if not self.path or self.busy:
            return
        self.points = None
        try:
            with Video(self.path) as v:
                self.set_preview(v.frame(t), t)
        except (ValueError, cv.error) as e:
            self.warn(e)
            return
        self.list.selection_clear(0, "end")
        e = None
        if self.analysis_range and self.analysis_range[0] <= t <= self.analysis_range[1]:
            e = next((item for item in reversed(self.events) if item.time <= t), None)
        self.paint_board(e, show_move=False)
        self.details.set(f"Кадр {stamp(t)}. " + ("Справа последняя распознанная позиция."
                          if e else "Для анализа с этого места нажмите «Кадр → старт»."))

    def use_current(self):
        if self.preview_time is not None and not self.busy:
            self.start.set(f"{self.preview_time:.3f}")
            self.info.set("Этот кадр теперь старт. Если ракурс изменился, найдите доску заново.")

    def start_job(self, name, fn):
        if self.busy:
            return
        self.cancel_scrub()
        self.slider.state(["disabled"])
        self.busy = True
        self.job_name = name
        self.stop.clear()
        for b in self.buttons:
            b.state(["disabled"])
        self.progress.set(0)
        def work():
            try:
                self.pending.put(("done", fn()))
            except Exception as e:
                self.pending.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def auto(self, run_after=False):
        try:
            t, end = self.interval()
        except ValueError as e:
            self.warn(e)
            return
        path = self.path
        self.info.set("Ищу сетку 8×8 в первых кадрах выбранного отрезка…")
        self.start_job("find", lambda: (find_in_video(path, t, min(12, end-t), self.stop.is_set), run_after))

    def pick_corners(self):
        if not self.path:
            return
        self.cancel_scrub()
        self.points = []
        self.paint_video()
        self.info.set("Кликните по углам игровой сетки: верхний левый → правый → нижний правый → нижний левый.")

    def click(self, e):
        if self.points is None or self.preview is None or self.busy:
            return
        ox, oy = self.video_origin
        x, y = (e.x-ox)/self.video_scale, (e.y-oy)/self.video_scale
        h, w = self.preview.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        self.points.append((x, y))
        if len(self.points) == 4:
            try:
                self.board = manual(self.preview, self.points)
                self.use_current()
                self.info.set(f"Углы заданы на {stamp(self.preview_time)}. Это теперь старт анализа.")
            except ValueError:
                self.info.set("Углы не образуют нужный четырёхугольник. Нажмите «4 угла вручную» и повторите.")
            self.points = None
        self.paint_video()

    def run_analysis(self):
        if self.board is None:
            self.info.set("Сначала найдите доску или укажите её углы.")
            return
        try:
            s, e = self.interval()
        except ValueError as err:
            self.warn(err)
            return
        self.points = None
        self.info.set("Сравниваю устойчивые позиции…")
        self.events = []
        self.list.delete(0, "end")
        path, board = self.path, self.board
        rate = 10 if self.fast_moves.get() else 5
        self.analysis_board = board
        self.analysis_range = (s,e)
        self.start_job("analysis", lambda: analyse(path, s, e, board,
            lambda t,n: self.pending.put(("progress", (100*(t-s)/max(e-s, .1), t, n))),
            self.stop.is_set, rate=rate))

    def poll(self):
        try:
            while True:
                kind, data = self.pending.get_nowait()
                if kind == "progress":
                    p, t, n = data
                    self.progress.set(p)
                    self.info.set(f"Кадр {stamp(t)} · устойчивых состояний: {n}")
                    continue
                self.busy = False
                self.slider.state(["!disabled"])
                for b in self.buttons:
                    b.state(["!disabled"])
                if kind == "error":
                    self.warn(data)
                elif self.job_name == "find":
                    result, run_after = data
                    if self.stop.is_set():
                        self.info.set("Поиск отменён.")
                    elif result:
                        t, self.board = result
                        self.start.set(f"{t:g}")
                        self.seek_start()
                        self.info.set(f"Доска найдена на {stamp(t)}. Проверьте, что рамка совпадает с краями клеток.")
                        if run_after:
                            self.run_analysis()
                    else:
                        self.info.set("Доска не найдена. Выберите кадр с доской или укажите четыре угла.")
                else:
                    self.events, skipped = data
                    self.list.delete(0, "end")
                    labels = {"initial": "Начальная позиция отрезка", "move": "Вероятный ход", "review": "Нужна проверка"}
                    for e in self.events:
                        color = ("Белые" if e.color == 1 else "Чёрные") if e.color else labels[e.kind]
                        inferred = " · порядок восстановлен" if e.inferred_order else ""
                        self.list.insert("end", f"{stamp(e.time)}   {color}  {e.notation}{inferred}")
                    partial = self.stop.is_set()
                    if not partial:
                        self.progress.set(100)
                    prefix = "Остановлено" if partial else "Готово"
                    n = sum(e.kind == "move" for e in self.events)
                    review = sum(e.kind == "review" for e in self.events)
                    self.info.set(f"{prefix}: ходов-кандидатов {n}, спорных изменений {review}, отброшено кадров {skipped}.")
                    if self.events:
                        self.list.selection_set(0)
                        self.show_event()
                    else:
                        self.details.set("Не нашлось стабильной позиции. Попробуйте уточнить углы и отрезок.")
                        self.paint_board()
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def show_event(self):
        sel = self.list.curselection()
        if not sel or not self.path or self.busy:
            return
        self.cancel_scrub()
        e = self.events[sel[0]]
        self.paint_board(e)
        self.details.set(f"Кадр {stamp(e.time)} · белых {e.position.count(1)}, чёрных {e.position.count(-1)}. "
                         + ("Два хода в одном наблюдении: порядок восстановлен, кадр общий." if e.inferred_order else
                            "Координаты по экрану." if e.kind == "move" else
                            "Жёлтые клетки изменились; ход не определён." if e.kind == "review" else
                            "Первая стабильная позиция выбранного отрезка."))
        try:
            with Video(self.path) as v:
                self.set_preview(v.frame(e.time), e.time)
        except (ValueError, cv.error) as err:
            self.warn(err)

    def set_preview(self, frame, time):
        self.preview = frame
        self.preview_time = time
        self.syncing_slider = True
        self.cursor.set(time)
        self.syncing_slider = False
        self.cursor_label.set(f"{stamp(time)} / {stamp(self.length)}")
        self.paint_video()

    def paint_video(self):
        c = self.picture
        c.delete("all")
        if self.preview is None:
            return
        h, w = self.preview.shape[:2]
        cw, ch = max(80, c.winfo_width()), max(80, c.winfo_height())
        self.video_scale = min(cw/w, ch/h)
        nw, nh = round(w*self.video_scale), round(h*self.video_scale)
        self.video_origin = ((cw-nw)//2, (ch-nh)//2)
        pic = cv.resize(self.preview, (nw, nh), interpolation=cv.INTER_AREA)
        pts = self.points if self.points is not None else (self.board.corners if self.board is not None else None)
        if pts is not None and len(pts):
            q = np.round(np.asarray(pts)*self.video_scale).astype(np.int32)
            cv.polylines(pic, [q], len(q)==4, (60, 211, 250), 2, cv.LINE_AA)
            for x, y in q:
                cv.circle(pic, (int(x),int(y)), 5, (60, 211, 250), -1)
        ok, png = cv.imencode(".png", pic)
        if not ok:
            return
        self.photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()), format="png")
        c.create_image(*self.video_origin, image=self.photo, anchor="nw")

    def rotate_board(self):
        self.rotation = (self.rotation + 1) % 4
        self.rotation_label.set(f"{self.rotation * 90}\u00b0")
        self.paint_board(self.display_event, self.display_show_move)

    def paint_board(self, event=None, show_move=True):
        self.display_event = event
        self.display_show_move = show_move
        c = self.diagram
        c.delete("all")
        cell, pad = 41, 20
        parity = self.board.parity if self.board is not None else 1
        for r in range(8):
            left = source_cell(r, 0, self.rotation)
            bottom = source_cell(7, r, self.rotation)
            c.create_text(10, pad+r*cell+cell/2,
                          text=axis_label(left, self.rotation % 2 == 1), fill=INK)
            c.create_text(pad+r*cell+cell/2, pad+8*cell+2,
                          text=axis_label(bottom, self.rotation % 2 == 0),
                          fill=INK, anchor="n")
        for idx in range(64):
            r, j = divmod(idx, 8)
            row, col = screen_cell(idx, self.rotation)
            x, y = pad+col*cell, pad+row*cell
            color = "#856a59" if (r+j)%2==parity else "#efdfc3"
            c.create_rectangle(x,y,x+cell,y+cell, fill=color, outline="")
            if event is None:
                continue
            if show_move and idx in event.changed:
                color = "#c03938" if idx in event.removed else "#eca62c"
                c.create_rectangle(x+2,y+2,x+cell-2,y+cell-2, outline=color,width=3)
            p = event.position[idx]
            if p:
                c.create_oval(x+7,y+7,x+cell-7,y+cell-7,
                              fill="#fff9ee" if p>0 else INK,
                              outline="#504a44" if p>0 else "#13191f",width=2)
        if show_move and event and event.origin is not None:
            ar, ac = screen_cell(event.origin, self.rotation)
            br, bc = screen_cell(event.target, self.rotation)
            c.create_line(pad+(ac+.5)*cell,pad+(ar+.5)*cell,
                          pad+(bc+.5)*cell,pad+(br+.5)*cell,
                          fill=ACCENT,width=4,arrow="last",
                          arrowshape=(11,13,6))

    def save(self):
        if not self.events:
            self.info.set("Пока нечего сохранять: сначала проведите анализ.")
            return
        dest = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if dest:
            try:
                result = {"video": self.path.name, "corners": self.analysis_board.corners.tolist(),
                          "events": [asdict(e) for e in self.events]}
                Path(dest).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                self.info.set(f"Сохранено: {Path(dest).name}")
            except OSError as err:
                self.warn(err)

if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
