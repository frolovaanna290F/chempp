"""Optional station I/O. Only an explicitly configured driver or lamp is used."""
import math
import os
import stat
import time


LAMP_CODES = {"blue": "1000", "green": "0100", "yellow": "0010", "red": "0001"}


def _connect_lamp(host):
    from motion.core import LedLamp
    return LedLamp(host)

class StationIO:
    """A camera driver periodically replaces a small text file containing 0 or 1."""

    def __init__(self, environ=None, lamp_factory=_connect_lamp):
        config = os.environ if environ is None else environ
        self.signal_path = config.get("MODULEC_PERSON_SIGNAL", "").strip()
        self.lamp_host = config.get("MODULEC_LAMP_HOST", "").strip()
        self._max_age = config.get("MODULEC_SIGNAL_MAX_AGE", "2")
        self.signal_error = None
        self.lamp_error = None
        self._lamp_factory = lamp_factory
        self._lamp = None
        self._sent_code = None
        self._failed_code = None
        self._retry_after = 0.0

    @property
    def has_signal(self):
        return bool(self.signal_path)

    @property
    def has_lamp(self):
        return bool(self.lamp_host)

    def read_person(self):
        """Return True on a configured sensor fault so detection stays paused."""
        if not self.has_signal:
            return False
        try:
            max_age = float(self._max_age)
            if not math.isfinite(max_age) or max_age <= 0:
                raise ValueError("MODULEC_SIGNAL_MAX_AGE должно быть положительным числом секунд")
            # A FIFO without a writer must not block the camera worker.
            flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
            descriptor = os.open(self.signal_path, flags)
            try:
                status = os.fstat(descriptor)
                if not stat.S_ISREG(status.st_mode):
                    raise ValueError("ожидается обычный файл текущего сигнала камеры")
                age = time.time() - status.st_mtime
                if not -max_age <= age <= max_age:
                    raise ValueError("камера не обновила сигнал в заданный срок")
                value = os.read(descriptor, 17)
                if len(value) > 16 or value.strip() not in (b"0", b"1"):
                    raise ValueError("ожидается единственный сигнал 0 или 1")
            finally:
                os.close(descriptor)
        except (OSError, ValueError) as error:
            self.signal_error = str(error)
            return True
        self.signal_error = None
        return value.strip() == b"1"

    def set_lamp(self, color):
        """Send a changed color. Return False if disabled, disconnected or retrying."""
        code = LAMP_CODES[color]
        if not self.has_lamp:
            return False
        if self._sent_code == code:
            return True
        if self._failed_code == code and time.monotonic() < self._retry_after:
            return False
        try:
            if self._lamp is None:
                self._lamp = self._lamp_factory(self.lamp_host)
            if self._lamp.setLamp(code) is False:
                raise OSError("контроллер лампы отклонил команду")
        except Exception as error:
            self.lamp_error = str(error) or type(error).__name__
            self._lamp = None
            self._sent_code = None
            self._failed_code = code
            self._retry_after = time.monotonic() + 1
            return False
        self.lamp_error = None
        self._failed_code = None
        self._sent_code = code
        return True
