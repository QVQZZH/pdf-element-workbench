"""Entrypoint for free Hugging Face Spaces (Gradio SDK / ZeroGPU, port 7860) serving the Vue 3 + FastAPI Workbench."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("STATIC_DIR", str(BACKEND_DIR / "static"))
os.environ.setdefault("DEFAULT_ENGINE_MODE", "local_demo")


def _register_zerogpu_if_needed() -> None:
    try:
        import gradio as gr  # type: ignore
        import spaces  # type: ignore

        @spaces.GPU(duration=10)
        def _ready() -> str:
            return "ok"

        with gr.Blocks() as stub:
            gr.Button("ping").click(fn=_ready, outputs=gr.Textbox())
        stub.launch(server_name="127.0.0.1", server_port=7861, prevent_thread_lock=True, ssr_mode=False, quiet=True)
        stub.close()
    except Exception:
        pass


import uvicorn  # noqa: E402
from app.main import app  # noqa: E402

if __name__ == "__main__":
    _register_zerogpu_if_needed()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
