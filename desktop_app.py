import threading
import time
import urllib.request
import uvicorn
import webview
from backend.main import app

HOST = "127.0.0.1"
PORT = 8000
BASE_URL = f"http://{HOST}:{PORT}"


def _run_server():
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


def _wait_for_backend(timeout_sec: float = 10.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/api/v1/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def main():
    server_thread = threading.Thread(target=_run_server, daemon=True)
    server_thread.start()
    _wait_for_backend()

    webview.create_window(
        title="AeroGuard FL — Local AAM Dispatch Software",
        url=f"{BASE_URL}/ui",
        width=1320,
        height=860,
        min_size=(1060, 720),
    )
    webview.start()


if __name__ == "__main__":
    main()