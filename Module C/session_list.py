"""Local session editor for the supplied Qt form."""
from pathlib import Path
from PyQt6.QtCore import QIODevice, QSaveFile, QStringListModel
from PyQt6.QtWidgets import QAbstractItemView, QFileDialog


def connect_session(w):
    panel = w.btnRunSession.parentWidget()
    panel.setEnabled(True)
    panel.setToolTip("Список изделий и ячеек для текущей сессии")
    w.btnRunSession.setEnabled(False)
    w.btnRunSession.setToolTip("Запуск движения на роботе выполняется в модуле Б")
    w.cbPlaces.setToolTip("Ячейка назначения для выбранной упаковки")
    w.leSessionPath.setPlaceholderText("Файл сессии .txt")

    model = QStringListModel(w.lvSession)
    w.lvSession.setModel(model)
    w.lvSession.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

    def add():
        product = w.cbObjects.currentText()
        place = w.cbPlaces.currentText()
        if not product or not place:
            w.write_log("Сессия: выберите изделие и ячейку")
            return
        rows = model.stringList()
        entry = f"{len(rows) + 1}. {product} → ячейка {place}"
        model.setStringList([*rows, entry])
        w.lvSession.scrollToBottom()
        w.write_log("Добавлено в сессию: " + entry)

    def remove_last():
        count = model.rowCount()
        if not count:
            w.write_log("Сессия пуста")
            return
        entry = model.data(model.index(count - 1))
        model.removeRow(count - 1)
        w.write_log("Удалено из сессии: " + entry)

    def clear():
        model.setStringList([])
        w.write_log("Очередь сессии очищена")

    def save():
        name = w.leSessionPath.text().strip()
        if not name:
            name, _ = QFileDialog.getSaveFileName(w, "Сохранить сессию", "", "Текст (*.txt)")
        if not name:
            return
        try:
            path = Path(name).expanduser()
            if path.suffix.lower() != ".txt":
                path = Path(str(path) + ".txt")
            target = QSaveFile(str(path))
            if not target.open(QIODevice.OpenModeFlag.WriteOnly):
                raise OSError(target.errorString())
            data = "".join(entry + "\n" for entry in model.stringList()).encode("utf-8")
            if target.write(data) != len(data):
                target.cancelWriting()
                raise OSError(target.errorString())
            if not target.commit():
                raise OSError(target.errorString())
        except (OSError, RuntimeError, ValueError) as error:
            w.write_log(f"Ошибка сохранения сессии: {error}", alarm=True)
            return
        w.leSessionPath.setText(str(path))
        w.write_log(f"Очередь сессии сохранена: {path}")

    w.btnAddObject.clicked.connect(add)
    w.btnDeleteLast.clicked.connect(remove_last)
    w.btnClearSession.clicked.connect(clear)
    w.btnDownloadSession.clicked.connect(save)
