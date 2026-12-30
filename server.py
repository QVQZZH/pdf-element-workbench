"""Entrypoint for free Hugging Face Spaces (Gradio SDK, port 7860) serving the Vue 3 + FastAPI Workbench."""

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

import uvicorn  # noqa: E402
from app.main import app  # noqa: E402

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
