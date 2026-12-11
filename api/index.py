"""APHELION `app` service — slim serverless API for the Vercel multi-service deployment.

vercel.json declares two services:
- ``web``  — the Next.js mission-control app (public; owns the catch-all rewrite),
             bound to this service through the ``APP_URL`` env var.
- ``app``  — this file (internal; Flask), installed from requirements-vercel.txt.

Endpoints:
- ``GET /health``   liveness probe; used by web/app/api/sim/route.ts through the binding.
- ``GET /registry`` the same policy registry the web app serves statically from
                    web/public/data/registry.json, so both services agree on one source.

Deliberately dependency-light: the heavy training stack in requirements.txt (torch & co.)
cannot run inside Vercel's 250 MB function limit. When a live-flight endpoint is added it
must keep to slim dependencies or move the simulation off Vercel.
"""
from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "web" / "public" / "data" / "registry.json"

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify(ok=True, service="app")


@app.get("/registry")
def registry():
    if not REGISTRY_PATH.exists():
        return jsonify(error="registry.json not found under web/public/data"), 501
    return jsonify(json.loads(REGISTRY_PATH.read_text(encoding="utf-8")))


if __name__ == "__main__":  # local smoke: python api/index.py
    app.run(port=8000)
