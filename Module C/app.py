import os 
os.environ["QT_QPA_PLATFORMTHEME"] = "generic"
import argparse
import hashlib
import json
import math
import stat
import sys
import time
from datetime import datetime
from pathlib import Path
from threading import Condition, Thread

import cv2
from PyQt6.QtCore import QObject, QPointF, QRectF, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QStandardItem
from PyQt6.QtWidgets import (
    QAbstractButton, QApplication, QFileDialog, QInputDialog, QMainWindow, QTableWidgetItem, QWidget,
)
from operator_form import build_form
from station_io import StationIO

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "sample" / "video.webm"
REFERENCE = ROOT / "reference" / "video.json"
NAMES = ("СтопКашель", "Боль СТОП", "Горлонорм")
FULL_ROI = (0., 0., 1., 1.)
DEMO_ROI = (88/640, 132/480, 335/640, 336/480)

def is_reference_video(source):
    if isinstance(source, int):
        return False
    try:
        info = json.loads(REFERENCE.read_text(encoding="utf-8"))
        path = Path(source)
        details = path.stat()
        if not stat.S_ISREG(details.st_mode) or info.get("size_bytes", details.st_size) != details.st_size:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest() == info["sha256"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False

class StationLamp(QObject):
    """Keep the most recent requested colour while the optional stand SDK is busy."""
    message = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.io = StationIO()
        self.condition = Condition()
        self.target = None
        self.closing = False
        self.thread = None

    def set_color(self, color, retry=True):
        if not self.io.has_lamp:
            return
        with self.condition:
            if self.target == (color, retry) or self.closing:
                return
            self.target = color, retry
            if self.thread is None:
                self.thread = Thread(target=self.run, name="station-lamp", daemon=True)
                self.thread.start()
            self.condition.notify_all()

    def run(self):
        previous_error = None
        while True:
            with self.condition:
                target = self.target
            color, retry = target
            sent = self.io.set_lamp(color)
            error = self.io.lamp_error
            if error != previous_error:
                self.message.emit("Ошибка лампы: " + error if error else "Связь с лампой восстановлена")
                previous_error = error
            with self.condition:
                if target != self.target:
                    continue
                self.condition.wait_for(lambda: self.closing or self.target != target,
                                        timeout=1.1 if retry and not sent else None)
                if self.closing and self.target == target:
                    return

    def close(self):
        with self.condition:
            self.closing = True
            self.condition.notify_all()


class Capture(QThread):
    """Owns the camera/file handle. The GUI can replace a source or replay a file."""
    frame = pyqtSignal(int, object, int, float)
    ended = pyqtSignal(int, str)

    def __init__(self):
        super().__init__()
        self.request = (0, str(SAMPLE))
        self.paused = False
        self.displayed = None

    def run(self):
        capture = None
        opened = -1
        try:
            while not self.isInterruptionRequested():
                serial, source = self.request
                if serial != opened:
                    if capture is not None:
                        capture.release()
                    opened = serial
                    capture = cv2.VideoCapture(source)
                    if not capture.isOpened():
                        self.ended.emit(serial, "Не удалось открыть источник")
                        capture.release()
                        capture = None
                        continue
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    fps = fps if math.isfinite(fps) and 1 <= fps <= 120 else 25.
                    index, started, deadline = 0, time.monotonic(), time.monotonic()
                if capture is None:
                    self.msleep(25)
                    continue
                if not isinstance(source, int) and (self.paused or (index and self.displayed != (serial, index - 1))):
                    deadline = time.monotonic()
                    self.msleep(10)
                    continue
                ok, image = capture.read()
                if not ok:
                    if isinstance(source, int):
                        message = "Камера недоступна"
                    else:
                        message = "Видео завершено" if index else "Не удалось прочитать первый кадр видео"
                    self.ended.emit(serial, message)
                    capture.release()
                    capture = None
                    continue
                timestamp = time.monotonic() - started if isinstance(source, int) else index / fps
                self.frame.emit(serial, image, index, timestamp)
                index += 1
                deadline = max(deadline + 1 / fps, time.monotonic())
                self.msleep(max(0, round((deadline - time.monotonic()) * 1000)))
        finally:
            if capture is not None:
                capture.release()


class Inference(QObject):
    """At most one frame is being processed. Loading and inference use this thread."""
    done = pyqtSignal(int, object, object, str)
    prepared = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.model = None
        self.series = -1

    def load_model(self):
        if self.model is None:
            from engine import Vision
            self.model = Vision()

    @pyqtSlot(object)
    def warm_up(self, frame):
        try:
            self.load_model()
            h, w = frame.shape[:2]
            self.model.process(frame.copy(), frame_index=0, time_s=0., roi=(0, 0, w, h),
                               enabled={0, 1, 2}, reject=True, people=True,
                               human_signal=False, reference=False)
            self.model.reset()
            self.prepared.emit("")
        except Exception as exc:
            self.prepared.emit(str(exc) or type(exc).__name__)

    @pyqtSlot(int, int, object, object)
    def process(self, ticket, series, frame, options):
        try:
            self.load_model()
            if series != self.series:
                self.model.reset()
                self.series = series
            annotated, result = self.model.process(frame.copy(), **options)
            self.done.emit(ticket, annotated, result, "")
        except Exception as exc:
            self.done.emit(ticket, None, None, str(exc) or type(exc).__name__)


class Video(QWidget):
    """Draw the original aspect ratio and map a mouse-dragged ROI to frame pixels."""
    roiChanged = pyqtSignal()

    def __init__(self, choose_zone=True):
        super().__init__()
        self.choose_zone = choose_zone
        self.setMinimumSize(320, 240)
        self.image = QImage()
        self.annotated = False
        self.region = FULL_ROI
        self.anchor = self.pointer = None
        if choose_zone:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def display(self, frame, annotated=False):
        self.annotated = annotated
        if frame is None:
            self.image = QImage()
        else:
            h, w = frame.shape[:2]
            self.image = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()
        self.update()

    def viewport(self):
        if self.image.isNull():
            return QRectF()
        scale = min(self.width() / self.image.width(), self.height() / self.image.height())
        w, h = self.image.width() * scale, self.image.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def normalized(self, point):
        box = self.viewport()
        return QPointF(max(0., min(1., (point.x() - box.x()) / box.width())),
                       max(0., min(1., (point.y() - box.y()) / box.height())))

    def pixels(self, width, height):
        x1, y1, x2, y2 = self.region
        return (min(width-1, int(x1 * width)), min(height-1, int(y1 * height)),
                max(1, round(x2 * width)), max(1, round(y2 * height)))

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101a21"))
        box = self.viewport()
        if box.isEmpty():
            p.setPen(QColor("#c9d6d9"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Ожидание видеопотока")
            return
        p.drawImage(box, self.image)
        if not self.choose_zone or (self.annotated and self.anchor is None):
            return
        if self.anchor is not None:
            r = QRectF(self.anchor, self.pointer).normalized()
            bounds = (r.left(), r.top(), r.right(), r.bottom())
        else:
            bounds = self.region
        x1, y1, x2, y2 = bounds
        p.setPen(QPen(QColor("#20cbd3"), 2, Qt.PenStyle.DashLine))
        p.drawRect(QRectF(box.x()+x1*box.width(), box.y()+y1*box.height(),
                          (x2-x1)*box.width(), (y2-y1)*box.height()).adjusted(1, 1, -1, -1))

    def mousePressEvent(self, event):
        if self.choose_zone and event.button() == Qt.MouseButton.LeftButton and self.viewport().contains(event.position()):
            self.anchor = self.pointer = self.normalized(event.position())
            self.update()

    def mouseMoveEvent(self, event):
        if self.anchor is not None:
            self.pointer = self.normalized(event.position())
            self.update()

    def mouseReleaseEvent(self, event):
        if self.anchor is None:
            return
        r = QRectF(self.anchor, self.normalized(event.position())).normalized()
        self.anchor = self.pointer = None
        if r.width() >= .03 and r.height() >= .03:
            self.region = (r.left(), r.top(), r.right(), r.bottom())
            self.roiChanged.emit()
        self.update()


class Window(QMainWindow):
    infer = pyqtSignal(int, int, object, object)
    prepare = pyqtSignal(object)

    def __init__(self, demo=False):
        super().__init__()
        self.setWindowTitle("Модуль В · Контроль продукции")
        self.resize(1020, 670)
        self.serial = self.series = self.ticket = 0
        self.active = self.busy = self.at_end = self.closing = False
        self.showing_detection = False
        self.warmup_sent = False
        self.model_ready = False
        self.last_index = -1
        self.latest = None
        self.source = str(SAMPLE)
        self.last_person = False
        self.last_defect = self.camera_alarm = self.camera_lost = False
        self.camera_signal_error = None
        self.lamp = StationLamp()
        self.lamp.message.connect(self.write_log)
        self.log_file = None
        try:
            folder = ROOT / "logs"
            folder.mkdir(exist_ok=True)
            self.log_file = (folder / datetime.now().strftime("vision-%Y%m%d-%H%M%S-%f.txt")).open("w", encoding="utf-8")
        except OSError as exc:
            self.log_error = str(exc)

        build_form(self, Video, NAMES)

        self.model_thread = QThread(self)
        self.worker = Inference()
        self.worker.moveToThread(self.model_thread)
        self.infer.connect(self.worker.process)
        self.prepare.connect(self.worker.warm_up)
        self.worker.prepared.connect(self.on_prepared)
        self.worker.done.connect(self.on_result)
        self.model_thread.finished.connect(self.worker.deleteLater)
        self.model_thread.start()
        self.capture = Capture()
        self.capture.frame.connect(self.on_frame)
        self.capture.ended.connect(self.on_end)
        self.open_source(str(SAMPLE))
        self.demo_pending = demo
        self.capture.start()
        if not self.log_file:
            self.write_log("Не удалось открыть файл логов: " + self.log_error)

    def journal_text(self):
        return "\n".join(line for line, _ in self.journal)

    def export(self, kind, field):
        suffix, mask = (".xlsx", "Excel (*.xlsx)") if kind == "stats" else (".txt", "Текст (*.txt)")
        name = field.text().strip()
        if not name:
            name, _ = QFileDialog.getSaveFileName(self, "Сохранить файл", "", mask)
        if not name:
            return
        path = Path(name).expanduser()
        if path.suffix.lower() != suffix:
            path = Path(str(path) + suffix)
        try:
            if kind == "stats":
                from openpyxl import Workbook
                book = Workbook()
                sheet = book.active
                sheet.title = "Статистика"
                sheet.append(["Категория", "Годные", "Брак", "Всего", "% годных", "Время регистрации"])
                for row in range(4):
                    name = self.table.item(row, 0).text()
                    good, bad, total = [int(self.table.item(row, col).text()) for col in (1, 2, 3)]
                    stamp = getattr(self, f"leTime3{row + 1}").text() if row < 3 else ""
                    sheet.append([name, good, bad, total, good / total if total else None, stamp])
                    sheet.cell(row + 2, 5).number_format = "0.0%"
                sheet.column_dimensions["A"].width = 20
                sheet.column_dimensions["F"].width = 22
                if self.reference:
                    sheet.append([])
                    sheet.append([self.recognition.text()])
                book.save(path)
            else:
                lines = [text for text, alarm in self.journal if kind == "logs" or alarm]
                path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            field.setText(str(path))
            self.write_log("Сохранён файл: " + str(path))
        except (OSError, ValueError, ImportError) as exc:
            self.write_log("Не удалось сохранить файл: " + str(exc), alarm=True)

    def write_log(self, msg, alarm=False):
        line = datetime.now().strftime("%H:%M:%S") + "  " + msg
        self.journal.append((line, alarm))
        item = QStandardItem(line)
        if alarm:
            item.setForeground(QColor("#a91822"))
            font = item.font()
            font.setBold(True)
            item.setFont(font)
        self.log_model.appendRow(item)
        if self.log_model.rowCount() > 400:
            self.log_model.removeRow(0)
        self.log.scrollToBottom()
        print(line, flush=True)
        if self.log_file:
            try:
                self.log_file.write(line + "\n")
                self.log_file.flush()
            except OSError as exc:
                self.log_file.close()
                self.log_file = None
                self.write_log("Ошибка записи логов: " + str(exc))

    def show_status(self, label, bg, fg):
        text = "●  " + label
        if self.status.text() != text:
            self.status.setText(text)
            self.status.setStyleSheet(f"background:{bg};color:{fg};font-weight:600;padding:8px")

    def refresh_status(self):
        camera = isinstance(self.source, int)
        if not camera and self.stream_error:
            color = "red"
            self.show_status(self.stream_error, "#9d2226", "white")
        elif not camera and self.capture.paused:
            color = "yellow"
            self.show_status("Видео на паузе", "#fff1cf", "#604307")
        elif camera and self.camera_lost:
            color = "red"
            self.show_status("Камера недоступна", "#9d2226", "white")
        elif camera and self.camera_signal_error:
            color = "red"
            self.show_status("Нет сигнала датчика. Детекция изделий остановлена", "#9d2226", "white")
        elif (self.active and self.last_person) or (camera and self.camera_alarm):
            color = "red"
            self.show_status("Человек в зоне. Детекция изделий остановлена", "#c01e24", "white")
        elif self.active and self.last_defect:
            color = "yellow"
            self.show_status("Обнаружен брак", "#ffe4a0", "#604307")
        elif self.active and camera and not self.showing_detection:
            color = "blue"
            self.show_status("Ожидание результата камеры", "#e0eafa", "#1b4b81")
        elif self.active:
            color = "green"
            self.show_status("Детекция включена", "#d9eee2", "#278b56")
        elif self.at_end:
            color = "blue"
            self.show_status("Источник остановлен", "#ebe8e3", "#5a5348")
        else:
            color = "blue"
            self.show_status("Ожидание", "#e0eafa", "#2b5b92")
        if getattr(self, "display_color", None) != color:
            self.display_color = color
            for key, light, bg in (("blue", self.lWait, "#3162aa"), ("green", self.lWork, "#24744c"),
                                   ("yellow", self.lPause, "#ffcb5c"), ("red", self.lStop, "#ab2029")):
                fg = "#402c08" if key == "yellow" else "white"
                light.setStyleSheet(f"background:{bg};color:{fg};font-weight:bold;padding:3px" if key == color else "")
        presence = self.last_person or (camera and self.camera_alarm)
        fault = camera and (self.camera_lost or self.camera_signal_error)
        self.label_9.setStyleSheet("background:#ab2029;color:white;font-weight:bold" if presence and not fault else "")
        if camera:
            self.lamp.set_color(color)

    def leave_camera(self):
        if isinstance(self.source, int):
            alarm = self.camera_alarm or self.camera_signal_error or self.camera_lost
            self.lamp.set_color("red" if alarm else "blue", retry=False)

    def show_recognition(self, score=None):
        self.recognition.setVisible(self.reference)
        if self.reference:
            correct, tested = score or (0, 0)
            value = "—"
            if tested:
                percent = f"{100 * correct / tested:.1f}".replace(".", ",")
                value = f"{percent} % ({correct}/{tested})"
            self.recognition.setText("Распознавание по разметке: " + value)

    def show_counts(self, counts):
        for i, (ok, rejected) in enumerate(counts, 1):
            good_field, bad_field = getattr(self, f"sb1{i}"), getattr(self, f"sb2{i}")
            if (good_field.value(), bad_field.value()) != (ok, rejected):
                good_field.setValue(ok)
                bad_field.setValue(rejected)
                getattr(self, f"leTime3{i}").setText(datetime.now().strftime("%H:%M:%S") if ok or rejected else "")
        good = sum(pair[0] for pair in counts)
        bad = sum(pair[1] for pair in counts)
        for row, (label, (ok, rejected)) in enumerate(zip((*NAMES, "Итого"), (*counts, (good, bad)))):
            total = ok + rejected
            pct = f"{100 * ok / total:.1f}" if total else "—"
            for column, value in enumerate((label, ok, rejected, total, pct)):
                item = self.table.item(row, column)
                if item is None:
                    item = QTableWidgetItem()
                    self.table.setItem(row, column, item)
                if item.text() != str(value):
                    item.setText(str(value))

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите видео", str(SAMPLE.parent), "Видео (*.webm *.mp4 *.avi *.mov *.mkv);;Все файлы (*)")
        if path:
            self.open_source(path, active=True)
            self.demo_pending = not self.model_ready
            self.write_log("Детекция включена")

    def open_camera(self):
        index, ok = QInputDialog.getInt(self, "RGB-камера", "Номер устройства", 0, 0, 16)
        if ok:
            self.open_source(index)

    def replay(self):
        self.open_source(self.source, self.active)

    def toggle_playback(self):
        if isinstance(self.source, int) or self.at_end or self.latest is None:
            return
        paused = not self.capture.paused
        self.capture.paused = paused
        self.playback_button.setText("Продолжить видео" if paused else "Стоп видео")
        self.refresh_status()
        self.write_log("Видео на паузе" if paused else "Воспроизведение продолжено")
        if paused:
            if self.demo_pending:
                self.demo_pending = False
                if not self.active:
                    self.toggle_detection()
            return
        if self.held_result is not None:
            result, self.held_result = self.held_result, None
            self.on_result(*result)
        if self.held_frame is not None:
            frame, self.held_frame = self.held_frame, None
            self.on_frame(*frame)
        self.dispatch()
        if self.end_message and not self.busy:
            self.finish_source()

    def open_source(self, source, active=False):
        self.demo_pending = False
        self.leave_camera()
        self.source = source
        self.serial += 1
        self.series += 1
        self.ticket += 1
        self.latest = None
        self.last_index = -1
        self.end_message = None
        self.capture.paused = False
        self.held_frame = self.held_result = None
        self.playback_button.setText("Стоп видео")
        self.playback_button.setEnabled(False)
        self.showing_detection = False
        self.last_defect = False
        self.camera_lost = self.camera_lost and isinstance(source, int)
        self.active, self.at_end, self.last_person = active, False, False
        self.reference = is_reference_video(source)
        self.video.display(None)
        self.raw_video.display(None)
        self.stream_error = None
        self.video.region = DEMO_ROI if self.reference else FULL_ROI
        camera = isinstance(source, int)
        wired = camera and self.lamp.io.has_signal
        self.checks[4].setEnabled(not wired)
        if wired:
            self.checks[4].setChecked(True)
        if camera:
            self.external.setChecked(False)
        self.external.setEnabled(not camera)
        self.replay_button.setEnabled(not camera)
        title = f"Камера {source}" if isinstance(source, int) else Path(source).name
        self.source_label.setText(title)
        self.source_label.setToolTip(str(source))
        self.position.setText("—")
        self.toggle.setText("Остановить детекцию" if active else "Начать детекцию")
        self.show_counts([[0, 0]] * 3)
        self.show_recognition()
        self.refresh_status()
        self.capture.request = (self.serial, source)
        self.write_log("Источник: " + title)

    def toggle_detection(self):
        self.demo_pending = False
        if self.at_end and not self.active:
            self.open_source(self.source, True)
        else:
            self.active = not self.active
            self.ticket += 1
            self.last_index = -1
            self.showing_detection = False
            self.last_defect = False
            self.last_person = self.active and self.external.isChecked() and self.checks[4].isChecked()
            self.toggle.setText("Остановить детекцию" if self.active else "Начать детекцию")
            if self.latest:
                self.video.display(self.latest[0])
            self.refresh_status()
        self.write_log("Детекция включена" if self.active else "Детекция остановлена")
        self.dispatch()

    def full_roi(self):
        self.video.region = FULL_ROI
        self.video.update()
        self.change_roi()

    def change_roi(self):
        self.write_log("Изменена рабочая зона")
        self.change_options()

    def change_options(self):
        self.ticket += 1
        self.showing_detection = False
        sender = self.sender()
        if isinstance(sender, QAbstractButton):
            self.write_log(sender.text() + (" — вкл." if sender.isChecked() else " — выкл."),
                           alarm=sender is self.external and sender.isChecked())
        if self.latest:
            self.video.display(self.latest[0])
        if not self.checks[4].isChecked():
            self.last_person = False
        elif self.external.isChecked() and self.active:
            self.last_person = True
        if not self.checks[3].isChecked():
            self.last_defect = False
        self.refresh_status()

    def dispatch(self):
        if self.busy or not self.active or self.latest is None or self.closing or self.capture.paused:
            return
        frame, index, timestamp = self.latest
        if index == self.last_index:
            return
        h, w = frame.shape[:2]
        options = dict(time_s=timestamp, frame_index=index, roi=self.video.pixels(w, h),
                       enabled={i for i in range(3) if self.checks[i].isChecked()},
                       reject=self.checks[3].isChecked(), people=self.checks[4].isChecked(),
                       human_signal=self.external.isChecked(), reference=self.reference,
                       camera=isinstance(self.source, int))
        self.last_index, self.busy = index, True
        self.infer.emit(self.ticket, self.series, frame, options)

    @pyqtSlot(int, object, int, float)
    def on_frame(self, serial, frame, index, timestamp):
        if serial != self.serial or self.closing:
            return
        if self.capture.paused:
            self.held_frame = (serial, frame, index, timestamp)
            return
        self.capture.displayed = (serial, index)
        if self.latest is None:
            self.playback_button.setEnabled(not isinstance(self.source, int))
        self.latest = (frame, index, timestamp)
        self.raw_video.display(frame)
        if self.camera_lost:
            self.camera_lost = False
            self.refresh_status()
        self.position.setText(f"{int(timestamp)//60:02d}:{int(timestamp)%60:02d}")
        if not self.active or not self.showing_detection:
            self.video.display(frame)
        if not self.warmup_sent:
            self.warmup_sent, self.busy = True, True
            self.prepare.emit(frame)
        self.dispatch()

    @pyqtSlot(str)
    def on_prepared(self, error):
        self.busy = False
        if self.closing:
            return
        self.model_ready = not error
        self.write_log("Ошибка подготовки детектора: " + error if error else "Детектор готов")
        if self.demo_pending and not error:
            self.open_source(self.source, active=True)
            self.write_log("Детекция включена")
        self.dispatch()
        if self.end_message and not self.busy and not self.capture.paused:
            self.finish_source()

    @pyqtSlot(int, object, object, str)
    def on_result(self, ticket, annotated, result, error):
        self.busy = False
        if self.closing:
            return
        if ticket == self.ticket and self.active:
            if self.capture.paused:
                self.held_result = (ticket, annotated, result, error)
                return
            if error:
                self.toggle_detection()
                self.write_log("Ошибка детекции: " + error, alarm=True)
            else:
                self.video.display(annotated, annotated=True)
                self.showing_detection = True
                self.last_person = result["person"]
                self.last_defect = any(item["defect"] for item in result.get("detections", []))
                if isinstance(self.source, int):
                    self.camera_alarm = self.last_person
                    self.camera_signal_error = result.get("signal_error")
                self.refresh_status()
                self.show_counts(result["counts"])
                self.show_recognition(result.get("recognition"))
                for event in result["events"]:
                    self.write_log(event, alarm=self.last_person)
        self.dispatch()
        if self.end_message and not self.busy and not self.capture.paused:
            self.finish_source()

    @pyqtSlot(int, str)
    def on_end(self, serial, msg):
        if serial != self.serial or self.closing:
            return
        # A file can end while the final frame is still being analysed.
        self.end_message = msg
        if not self.capture.paused and not (self.active and self.busy):
            self.finish_source()

    def finish_source(self):
        self.at_end, self.active, self.last_person = True, False, False
        self.playback_button.setEnabled(False)
        self.camera_lost = isinstance(self.source, int)
        if not self.camera_lost and self.latest is None:
            message = self.end_message if self.end_message == "Не удалось прочитать первый кадр видео" else "Не удалось прочитать видео"
            self.stream_error = message + ": " + Path(self.source).name
        self.ticket += 1
        self.toggle.setText("Начать детекцию")
        self.refresh_status()
        self.write_log(self.stream_error or self.end_message, alarm=bool(self.stream_error or self.camera_lost))
        self.end_message = None

    def closeEvent(self, event):
        if self.capture.isRunning() or self.model_thread.isRunning():
            event.ignore()
            if not self.closing:
                self.closing = True
                self.leave_camera()
                self.lamp.close()
                self.capture.requestInterruption()
                self.model_thread.quit()
            QTimer.singleShot(60, self.close)
            return
        if self.log_file:
            self.log_file.close()
        event.accept()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Пульт контроля продукции")
    parser.add_argument("--demo", action="store_true", help="начать детекцию с первого кадра комплектного видео")
    options, qt_args = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_args])
    window = Window(demo=options.demo)
    window.show()
    sys.exit(app.exec())
