"""Entrypoint for free Hugging Face Spaces (Gradio SDK / ZeroGPU, port 7860) serving the Vue 3 + FastAPI Workbench."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
STATIC_DIR = BACKEND_DIR / "static"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("STATIC_DIR", str(STATIC_DIR))
os.environ.setdefault("DEFAULT_ENGINE_MODE", "local_demo")


def _register_zerogpu_if_needed() -> None:
    """
    On Hugging Face ZeroGPU Spaces, the `spaces` package requires at least one
    @spaces.GPU function registered via Blocks.launch() during startup.
    Runs a quick loopback launch + close purely to satisfy the ZeroGPU broker,
    then hands port 7860 cleanly to FastAPI/Uvicorn. No-op outside ZeroGPU.
    """
    try:
        import spaces  # type: ignore
        import gradio as gr  # type: ignore
    except ImportError:
        return

    try:
        @spaces.GPU(duration=10)
        def _zerogpu_ready() -> str:
            return "ok"

        with gr.Blocks() as stub:
            btn = gr.Button("ping")
            out = gr.Textbox()
            btn.click(fn=_zerogpu_ready, outputs=out)

        stub.launch(
            server_name="127.0.0.1",
            server_port=7861,
            prevent_thread_lock=True,
            ssr_mode=False,
            quiet=True,
        )
        stub.close()
        print("[ZeroGPU] Registered @spaces.GPU startup hook cleanly.", flush=True)
    except Exception as exc:
        print(f"[ZeroGPU] Startup registration skipped: {exc}", flush=True)


import uvicorn  # noqa: E402
from app.main import app  # noqa: E402

if __name__ == "__main__":
    _register_zerogpu_if_needed()
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
