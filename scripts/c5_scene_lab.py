"""Independent local SS-TXT-2 receiver. Optional alternative to server.py."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.c5_routes import router

app = FastAPI(title="StormSlice C5 Scene Lab")
app.include_router(router)
app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1] / "web/c5", html=True), name="scene-lab")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8770)
