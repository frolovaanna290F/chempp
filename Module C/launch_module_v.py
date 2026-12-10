"""Portable bootstrap for the macOS and Windows shortcuts."""
import os
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"
LOCAL_ENV = ROOT / ".venv"
LOCAL_PYTHON = LOCAL_ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
RUNTIME_TEST = "import struct,sys;sys.exit(not(sys.version_info[:2]==(3,12) and struct.calcsize('P')==8))"


def requirements_present():
    if sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        return False
    for line in REQUIREMENTS.read_text(encoding="utf-8-sig").splitlines():
        spec = line.partition("#")[0].strip()
        if not spec:
            continue
        name, sep, expected = spec.partition("==")
        if not sep or not expected:
            raise ValueError(f"В requirements.txt ожидается имя==версия: {spec}")
        try:
            actual = version(name.strip())
        except PackageNotFoundError:
            return False
        # CPU/CUDA wheels may add a local build tag to the same pinned version.
        if (actual if "+" in expected else actual.split("+", 1)[0]) != expected.strip():
            return False
    return True


def probe(python, *args):
    try:
        return subprocess.run([str(python), "-I", *args], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=15).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def ready(python):
    return probe(python, str(Path(__file__)), "--check-environment")


def configured_python():
    path = os.environ.get("MODULE_V_PYTHON")
    if not path and sys.platform == "darwin":
        hint = ROOT / "python-macos.local"
        if hint.is_file():
            path = hint.read_text(encoding="utf-8-sig").strip()
    if path:
        return Path(path).expanduser()
    return None


@contextmanager
def install_lock():
    with (ROOT / ".module-v-install.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                if lock.tell() == 0:
                    lock.write(b"0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Установка уже идёт в другом окне или папка недоступна для записи.") from error
        yield


def choose_python():
    external = configured_python()
    for candidate in (LOCAL_PYTHON, external):
        if candidate and candidate.is_file() and ready(candidate):
            return candidate

    with install_lock():
        if LOCAL_PYTHON.is_file() and ready(LOCAL_PYTHON):
            return LOCAL_PYTHON
        if not LOCAL_ENV.exists():
            print("Создаю окружение Python в папке приложения…", flush=True)
            subprocess.run([sys.executable, "-I", "-m", "venv", str(LOCAL_ENV)], check=True)
        if not probe(LOCAL_PYTHON, "-c", RUNTIME_TEST):
            raise RuntimeError("Окружение .venv повреждено или создано для другой системы. "
                               "Переименуйте папку .venv и запустите программу снова.")
        print("Устанавливаю библиотеки. При первом запуске потребуется интернет или локальный архив колёс pip.", flush=True)
        subprocess.run([str(LOCAL_PYTHON), "-I", "-m", "pip", "--disable-pip-version-check", "install",
                        "-r", str(REQUIREMENTS)], check=True)
        if not ready(LOCAL_PYTHON):
            raise RuntimeError("После установки версии библиотек расходятся с requirements.txt.")
    return LOCAL_PYTHON


def main():
    if sys.argv[1:] == ["--check-environment"]:
        return int(not requirements_present())
    if not (ROOT / "app.py").is_file() or not REQUIREMENTS.is_file():
        raise RuntimeError("Распакуйте всю папку приложения. Рядом с лаунчером нужны app.py и requirements.txt.")
    python = choose_python()
    print("Запускаю пульт модуля В…", flush=True)
    return subprocess.call([str(python), "-s", str(ROOT / "app.py"), "--demo", *sys.argv[1:]], cwd=ROOT)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Запуск прерван.")
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Ошибка запуска: {error}", file=sys.stderr)
        sys.exit(1)
