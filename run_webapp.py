"""
NeuroScan 3D Web Application Launcher
Starts the FastAPI web server on http://127.0.0.1:8000
"""

import os
import sys
import webbrowser
from pathlib import Path

# Ensure root is in python path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
backend_path = ROOT / "webapp" / "backend"
if str(backend_path) not in sys.path:
    sys.path.insert(0, str(backend_path))

import uvicorn

if __name__ == "__main__":
    host = "127.0.0.1"
    port = 8000
    url = f"http://{host}:{port}"
    
    print("\n" + "=" * 60)
    print("   NEUROSCAN 3D — CLINICAL AI WEB APPLICATION")
    print(f"   URL: {url}")
    print("   Architecture: UNet3D_v5 with Marginal Recovery Readout")
    print("=" * 60 + "\n")

    # Try to open the browser automatically
    try:
        webbrowser.open(url)
    except Exception:
        pass

    uvicorn.run("webapp.backend.app:app", host=host, port=port, reload=False, log_level="info")

