
import shutil
import sys
from pathlib import Path
import os

print("Python:", sys.version.split()[0])
print("FFmpeg:", shutil.which("ffmpeg") or "NOT FOUND")

engine = Path(os.getenv("SADTALKER_DIR", "/opt/SadTalker"))

print("SadTalker folder:", engine)
print(
    "inference.py:",
    "FOUND" if (engine / "inference.py").is_file()
    else "NOT FOUND"
)
