"""Chép model Pico và vector golden vào data/ để `pio run -t uploadfs` nạp lên partition models.
Dùng: py prep_data.py [case0|case1|case2]"""
import shutil, sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
case = sys.argv[1] if len(sys.argv) > 1 else "case0"
data = Path(__file__).resolve().parent / "data"
shutil.rmtree(data, ignore_errors=True)
data.mkdir()
shutil.copy(root / "models/int8/espdet_pico_224_phone_head_int8.espdl", data / "model.espdl")
g = root / "board/golden/pico" / case
shutil.copy(g / "input_int8.bin", data / "input_int8.bin")
for pat in ("sim_*.bin", "fp32_*.bin"):
    for f in g.glob(pat):
        shutil.copy(f, data / f.name)
print("data/:", sorted(p.name for p in data.iterdir()))
