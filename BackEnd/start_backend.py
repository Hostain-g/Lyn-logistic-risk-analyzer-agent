"""Start the Lean Logistics website with the project Python environment."""

import os
from pathlib import Path
import subprocess
import sys


def stored_openai_key(folder):
    # Windows DPAPI protects the saved API key for the Windows account that stored it.
    key_file = folder / ".openai-key.dpapi"
    if os.name != "nt" or not key_file.is_file():
        return ""
    import ctypes
    from ctypes.wintypes import DWORD

    class DataBlob(ctypes.Structure):
        _fields_ = [("length", DWORD), ("data", ctypes.c_void_p)]

    try:
        encrypted = bytes.fromhex(key_file.read_text(encoding="ascii"))
    except (OSError, ValueError):
        return ""
    buffer = ctypes.create_string_buffer(encrypted)
    source = DataBlob(len(encrypted), ctypes.addressof(buffer))
    result = DataBlob()
    no_prompt = 1  # CRYPTPROTECT_UI_FORBIDDEN
    if not ctypes.windll.crypt32.CryptUnprotectData(ctypes.byref(source), None, None, None, None,
                                                    no_prompt, ctypes.byref(result)):
        return ""
    try:
        return ctypes.string_at(result.data, result.length).decode("utf-16-le").strip()
    except UnicodeDecodeError:
        return ""
    finally:
        ctypes.memset(result.data, 0, result.length)
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(result.data))


def main():
    folder = Path(__file__).resolve().parent
    project = folder.parent
    python = project / ".venv" / "Scripts" / "python.exe"
    server = folder / "server.py"
    if not python.is_file() or not server.is_file():
        print("Check that the project root contains .venv and BackEnd contains server.py.", file=sys.stderr)
        return 1

    environment = os.environ.copy()
    tesseract = project / "Tesseract"
    if (tesseract / "tesseract.exe").is_file():
        environment["PATH"] = os.pathsep.join((str(tesseract), environment.get("PATH", "")))
        tessdata = tesseract / "tessdata"
        if (tessdata / "eng.traineddata").is_file():
            environment["TESSDATA_PREFIX"] = str(tessdata)

    args = sys.argv[1:]
    server_args = [arg for arg in args if arg not in {"--api", "--offline"}]
    # Offline mode skips stored and inherited provider credentials.
    if "--offline" in args:
        environment.pop("OPENAI_API_KEY", None)
        environment.pop("ANTHROPIC_API_KEY", None)
    elif not (environment.get("OPENAI_API_KEY") or environment.get("ANTHROPIC_API_KEY")):
        # An explicit environment key takes priority over the saved Windows credential.
        if key := stored_openai_key(folder):
            environment["OPENAI_API_KEY"] = key

    return subprocess.call([str(python), "-B", str(server), *server_args], cwd=folder, env=environment)


if __name__ == "__main__":
    raise SystemExit(main())
