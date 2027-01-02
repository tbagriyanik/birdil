"""Web UI for birdil (chat + settings).

Run:
    python run_web.py
Then open the printed URL in your browser.

The API lives in ``server/`` and the browser assets in ``static/``.
"""

import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn  # noqa: E402

from server import model_service  # noqa: E402
from server.app import app  # noqa: E402
from server.config import HOST, PORT, STRICT_PORT  # noqa: E402


def _bind() -> socket.socket:
    """Bind ``PORT``, or the next free one unless strict port mode is on."""
    candidates = [PORT] if STRICT_PORT else range(PORT, PORT + 20)
    for candidate in candidates:
        try:
            return socket.create_server((HOST, candidate))
        except OSError as exc:
            error = exc
    raise RuntimeError(
        f"Could not bind to any port in {PORT}-{candidates[-1]}: {error}")


def main():
    sock = _bind()
    print(f"birdil - Web UI running at http://{HOST}:{sock.getsockname()[1]} "
          f"(device: {model_service.DEVICE})", flush=True)
    # proxy_headers is off so that X-Forwarded-For cannot spoof the client
    # address; see BIRDIL_CLIENT_IP_HEADER for proxied deployments.
    server = uvicorn.Server(uvicorn.Config(
        app, loop="asyncio", proxy_headers=False, access_log=False,
        log_level="warning", timeout_keep_alive=5))
    # Runs the event loop (and therefore inference) on the main thread.
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:
        pass
    print("\nGörüşmek üzere! Bye!")


if __name__ == "__main__":
    main()
