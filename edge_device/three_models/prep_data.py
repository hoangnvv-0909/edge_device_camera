"""Chép ba model và vector golden vào data/ (SPIFFS, tên ngắn <= 31 ký tự).
Tên: <p>_model.espdl, <p>_in.bin, <p>_s_<tensor>.bin (mô phỏng INT8), <p>_f_<tensor>.bin (FP32).
p = rf (RetinaFace), mf (MobileFaceNet), pc (Pico).
Dùng: py prep_data.py [case0|case1|case2]   # vector golden (kiểm đầu ra từng model)
      py prep_data.py chainK                  # lô K ảnh thật cho chế độ chuỗi (xem chain_test/chain_manifest.json)"""
import json, shutil, sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
case = sys.argv[1] if len(sys.argv) > 1 else "case0"
data = Path(__file__).resolve().parent / "data"
if case.startswith("chain"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chain_test"))
    import prep_chain
    prep_chain.write_batch(int(case[5:]), data, models=False)  # ghi cNN.bin, không chép model
    for p, key in (("rf", "retinaface"), ("mf", "mobilefacenet"), ("pc", "pico")):
        shutil.copy(root / "models/int8" / json.load(open(root / "board/golden/manifest.json"))["models"][key]["file"], data / f"{p}_model.espdl")
    sys.exit(0)
shutil.rmtree(data, ignore_errors=True)
data.mkdir()
manifest = json.load(open(root / "board/golden/manifest.json"))["models"]
for p, key in (("rf", "retinaface"), ("mf", "mobilefacenet"), ("pc", "pico")):
    m = manifest[key]
    shutil.copy(root / "models/int8" / m["file"], data / f"{p}_model.espdl")
    names = [o["name"] for o in m["interface"]["outputs"]]
    g = root / "board/golden" / key / case
    shutil.copy(g / "input_int8.bin", data / f"{p}_in.bin")
    for f in g.glob("*.bin"):
        for pre, tag in (("sim_", "s"), ("fp32_", "f")):
            if f.name.startswith(pre):
                stem = f.stem[len(pre):]
                t = stem if stem in names else stem.split("_")[0]
                assert t in names, (f.name, names)
                shutil.copy(f, data / f"{p}_{tag}_{t}.bin")
files = sorted(data.iterdir())
print(len(files), "file,", sum(f.stat().st_size for f in files) // 1024, "KB")
for f in files:
    assert len(f.name) <= 28, f.name
