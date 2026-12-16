import cv2
import random
import numpy as np
from pathlib import Path

JUMLAH = 30
random.seed(42)

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
AUG_IMG = DATASET_DIR / "aug" / "images"
OUT_DIR = DATASET_DIR / "cek_visual"
OUT_DIR.mkdir(exist_ok=True)

# isi sesuai urutan kelas di data.yaml, misalnya ["brotowali", "bunga_telang", "cabai_jawa", "dst.."]
NAMA_KELAS = []

def gambar_bbox(img_path: Path, judul: str):
    """Baca gambar, lalu gambar semua bbox dari file label pasangannya."""
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Gambar tidak terbaca: {img_path}")
    tinggi, lebar = img.shape[:2]

    lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    baris = lbl_path.read_text().splitlines() if lbl_path.exists() else []
    jumlah = 0
    for ln in baris:
        parts = ln.split()
        if len(parts) != 5:
            continue
        c = int(parts[0])
        x, y, w, h = map(float, parts[1:])
        x1, y1 = int((x - w / 2) * lebar), int((y - h / 2) * tinggi)
        x2, y2 = int((x + w / 2) * lebar), int((y + h / 2) * tinggi)
        nama = NAMA_KELAS[c] if c < len(NAMA_KELAS) else str(c)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img, nama, (x1 + 4, max(y1 + 22, 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        jumlah += 1

    header = np.full((36, lebar, 3), 255, dtype=np.uint8)
    cv2.putText(header, f"{judul} | {jumlah} bbox", (8, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return np.vstack([header, img])

semua = sorted(AUG_IMG.glob("*.jpg"))
sampel = random.sample(semua, min(JUMLAH, len(semua)))

for aug_path in sampel:
    # "temulawak_42_aug0" -> "temulawak_42"
    stem_asli = aug_path.stem.rsplit("_", 1)[0]
    asli_path = DATASET_DIR / "images" / f"{stem_asli}.jpg"
    kiri = gambar_bbox(asli_path, "ASLI")
    kanan = gambar_bbox(aug_path, "AUGMENTASI")
    cv2.imwrite(str(OUT_DIR / f"{aug_path.stem}.jpg"), np.hstack([kiri, kanan]))

print(f"{len(sampel)} gambar perbandingan disimpan di: {OUT_DIR}")