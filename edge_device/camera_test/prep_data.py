"""Chep hai model (RetinaFace, MobileFaceNet) vao data/ de nap SPIFFS (pio run -t uploadfs).
Luu y: uploadfs ghi de ca phan vung, CSDL khuon mat (facedb.bin) tren chip se mat."""
import json, shutil
from pathlib import Path

root = Path(__file__).resolve().parents[2]
data = Path(__file__).resolve().parent / "data"
shutil.rmtree(data, ignore_errors=True)
data.mkdir()
m = json.load(open(root / "board/golden/manifest.json"))["models"]
for p, key in (("rf", "retinaface"), ("mf", "mobilefacenet")):
    shutil.copy(root / "models/int8" / m[key]["file"], data / f"{p}_model.espdl")
print(sorted(f.name for f in data.iterdir()))
