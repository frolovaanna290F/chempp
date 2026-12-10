"""Connect the vision operator's controls to the supplied Qt Designer form."""
from pathlib import Path

from PyQt6 import uic
from PyQt6.QtCore import QLibraryInfo, Qt, QTranslator
from PyQt6.QtGui import QStandardItemModel
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QPushButton, QScrollArea, QSizePolicy, QSplitter, QVBoxLayout, QWidget,
)
from session_list import connect_session

FORM = Path(__file__).with_name("design.ui")


def build_form(w, video_class, names):
    application = QApplication.instance()
    if not hasattr(application, "operator_translator"):
        translator = QTranslator(application)
        if translator.load("qtbase_ru", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
            application.installTranslator(translator)
        application.operator_translator = translator
    uic.loadUi(str(FORM), w)
    for button, caption in (
        (w.btnOnOff, "On"), (w.btnPause, "Pause"), (w.btnStop, "Stop"),
        (w.btnStartConveyer, "Start conveyer"), (w.btnToStart, "To start"),
        (w.btnActivateManual, "Manual"), (w.btnManualCart, "Manual cart"),
        (w.btnManualJoint, "Manual joint"), (w.btnGripperOnOff, "gripper on"),
        (w.btnSlotsClear, "Ячейки свободны"), (w.btnMoveOn, "Переместить"),
        (w.btnDeleteLast, "Delete last object"), (w.btnClearSession, "Clear session"),
        (w.btnAddObject, "Add object"), (w.btnDownloadSession, "Save seession"),
        (w.btnRunSession, "Run session"), (w.btnSaveStats, "Save stats"),
        (w.btnSaveLogs, "Save logs"), (w.btnSaveELogs, "Save e.logs"),
    ):
        button.setText(caption)
    canvas = w.takeCentralWidget()

    top = w.btnOnOff.parentWidget()
    manual = w.btnSaveStats.parentWidget()
    track = w.sldLinerTrack.parentWidget()
    motors = w.twMotorsStates.parentWidget()
    session = w.btnRunSession.parentWidget()
    logs = w.btnSaveLogs.parentWidget()
    lights = w.lWait.parentWidget()
    for light, caption in ((w.lWait, "Wait"), (w.lWork, "Work"),
                           (w.lPause, "Pause"), (w.lStop, "Stop"),
                           (w.label_9, "People in zone")):
        light.setText(caption)
    slots = w.btnSlotsClear.parentWidget()
    sources = w.btnVideo.parentWidget()
    cameras = w.lCamera1.parentWidget().parentWidget()
    filters = w.cbBox1.parentWidget()
    split = QSplitter()
    w.setCentralWidget(split)

    left_scroll = QScrollArea()
    left_scroll.setFrameShape(QFrame.Shape.NoFrame)
    left_scroll.setWidgetResizable(True)
    left_scroll.setWidget(canvas)
    split.addWidget(left_scroll)
    left = QGridLayout(canvas)
    left.setContentsMargins(6, 5, 3, 5)
    left.setSpacing(5)
    left.addWidget(top, 0, 0, 1, 4)
    left.addWidget(manual, 1, 0, 1, 4)
    left.addWidget(track, 2, 0, 1, 3)
    left.addWidget(motors, 3, 0, 1, 3)
    left.addWidget(logs, 4, 0)
    left.addWidget(lights, 4, 1)
    left.addWidget(slots, 4, 2)
    left.addWidget(session, 2, 3, 3, 1)
    for col, stretch in enumerate((5, 1, 1, 2)):
        left.setColumnStretch(col, stretch)
    left.setRowStretch(4, 1)

    for part in (top, w.groupBox, w.btnGripperOnOff.parentWidget(), track, session, slots):
        part.setEnabled(False)
        part.setToolTip("Аппаратное управление роботом в модуле В отключено")
    for item in (w.cbMoves, w.spinBox, w.btnMoveOn):
        item.setEnabled(False)
        item.setToolTip("Команды движения в модуле В отключены")

    motors.setTitle("Статистика зрения")
    w.table = w.twMotorsStates
    w.table.setRowCount(4)
    w.table.setColumnCount(5)
    w.table.setHorizontalHeaderLabels(["Категория", "Норма", "Брак", "Всего", "% нормы"])
    w.table.verticalHeader().hide()
    w.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    w.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    head = w.table.horizontalHeader()
    head.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    w.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    w.table.setMinimumHeight(113)
    w.recognition = QLabel()
    motors.layout().addWidget(w.recognition)
    for idx, name in enumerate(names, 1):
        for prefix in ("sb1", "sb2"):
            count = getattr(w, prefix + str(idx))
            count.setMaximum(999999)
            count.setReadOnly(True)
            count.setButtonSymbols(count.ButtonSymbols.NoButtons)
        getattr(w, "leTime3" + str(idx)).setReadOnly(True)
        getattr(w, "label_" + str(idx + 1)).setToolTip(name)

    w.log = w.lvLogs
    w.log_model = QStandardItemModel(w.log)
    w.log.setModel(w.log_model)
    w.log.setWordWrap(True)
    w.log.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    w.log.setTextElideMode(Qt.TextElideMode.ElideNone)
    w.journal = []
    for field, button, kind in ((w.leStatsPath, w.btnSaveStats, "stats"),
                                (w.leLogsPath, w.btnSaveLogs, "logs"),
                                (w.leELogsPath, w.btnSaveELogs, "alarms")):
        field.setPlaceholderText("Файл .xlsx" if kind == "stats" else "Файл .txt")
        button.clicked.connect(lambda _, k=kind, f=field: w.export(k, f))

    right = QWidget()
    right.setMinimumWidth(316)
    pane = QVBoxLayout(right)
    pane.setContentsMargins(4, 5, 6, 5)
    pane.setSpacing(4)
    split.addWidget(right)
    split.setChildrenCollapsible(False)
    split.setStretchFactor(0, 2)
    split.setStretchFactor(1, 1)
    split.setSizes([925, 460])
    w.btnVideo.setText("Открыть видео…")
    w.btnVideo.clicked.connect(w.open_file)
    w.btnCamera.setText("Камера…")
    w.btnCamera.clicked.connect(w.open_camera)
    w.replay_button = QPushButton("С начала")
    w.replay_button.clicked.connect(w.replay)
    sources.layout().addWidget(w.replay_button)
    pane.addWidget(sources)

    w.source_label = QLabel()
    w.source_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    w.position = QLabel()
    w.position.setMinimumWidth(w.position.fontMetrics().horizontalAdvance("00:00") + 4)
    row = QHBoxLayout()
    row.addWidget(w.source_label, 1)
    row.addWidget(w.position)
    w.playback_button = QPushButton("Стоп видео")
    w.playback_button.setObjectName("btnStopVideo")
    w.playback_button.clicked.connect(w.toggle_playback)
    row.addWidget(w.playback_button)
    reset = QPushButton("Весь кадр")
    reset.clicked.connect(w.full_roi)
    row.addWidget(reset)
    pane.addLayout(row)
    w.video = video_class()
    w.raw_video = video_class(choose_zone=False)
    for label, video, title in ((w.lCamera1, w.video, "Детекция"), (w.lCamera2, w.raw_video, "В реальности")):
        label.parentWidget().setTitle(title)
        layout = QVBoxLayout(label)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(video)
        video.setMinimumSize(160, 105)
    cameras.layout().setStretch(0, 3)
    cameras.layout().setStretch(1, 2)
    w.video.setToolTip("Выделите рабочую зону мышью")
    w.video.roiChanged.connect(w.change_roi)
    pane.addWidget(cameras, 1)
    w.status = QLabel()
    w.status.setWordWrap(True)
    pane.addWidget(w.status)
    people_toggle = QCheckBox("Человек в зоне", filters)
    original_button = w.btnDetectPeople
    filters.layout().removeWidget(original_button)
    original_button.hide()
    original_button.deleteLater()
    people_toggle.setObjectName("btnDetectPeople")
    w.btnDetectPeople = people_toggle
    w.checks = [w.cbBox1, w.cbBox2, w.cbBox3, w.cbReject, people_toggle]
    for check, label in zip(w.checks, (*names, "Брак", "Человек в зоне")):
        check.setText(label)
        check.setChecked(True)
        check.toggled.connect(w.change_options)
    w.external = QCheckBox("Сигнал датчика (имитация)")
    w.external.toggled.connect(w.change_options)
    w.toggle = w.btnDetectObjects
    w.toggle.clicked.connect(w.toggle_detection)
    grid = filters.layout()
    for control in (*w.checks, w.toggle, w.btnMoveOn):
        grid.removeWidget(control)
    for row, control in enumerate(w.checks[:4]):
        grid.addWidget(control, row, 0)
    grid.addWidget(w.btnDetectPeople, 0, 1)
    grid.addWidget(w.external, 1, 1)
    grid.addWidget(w.btnMoveOn, 2, 1)
    grid.addWidget(w.toggle, 3, 1)
    pane.addWidget(filters)
    w.label_9.setAlignment(Qt.AlignmentFlag.AlignCenter)
    connect_session(w)
    size = w.screen().availableGeometry()
    w.resize(min(1420, max(760, size.width()-30)), min(850, max(590, size.height()-55)))
