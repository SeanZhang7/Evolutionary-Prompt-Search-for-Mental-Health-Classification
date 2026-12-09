"""Provide the Qwen endpoint for one feedback reproduction run."""

from contextlib import contextmanager
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


@contextmanager
def feedback_endpoint(work_dir):
    external = os.environ.get("PROMPT_SEARCH_BASE_URL")
    if external:
        yield external.rstrip("/")
        return

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, PROMPT_SEARCH_CONTEXT_TOKENS="8192",
               PROMPT_SEARCH_MAX_NUM_SEQS="8", PROMPT_SEARCH_PORT=str(port),
               HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
    launcher = Path(__file__).resolve().parents[2] / "start_vllm.sh"
    log_path = Path(work_dir) / "vllm.log"
    print(f"Starting Qwen at {base_url}. Server log: {log_path}", flush=True)
    with log_path.open("ab") as log:
        server = subprocess.Popen(["bash", str(launcher)], env=env, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True)

    def stop_on_signal(signum, frame):
        raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, stop_on_signal) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        deadline = time.monotonic() + 900
        local = build_opener(ProxyHandler({}))
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with local.open(f"{base_url}/v1/models", timeout=2):
                    break
            except (URLError, OSError):
                time.sleep(1)
        else:
            raise RuntimeError(f"Qwen failed to start. See {log_path}")
        yield base_url
    finally:
        try:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
        except ProcessLookupError:
            server.wait()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
