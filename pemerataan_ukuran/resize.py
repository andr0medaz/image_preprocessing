import cv2
import os
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent   # .../preprocessing/pemerataan_ukuran

def letterbox_resize(img, target_size=640, pad_color=(114,114,114)):
    """
    Fungsi ini melakukan resize gambar ke target_size x target_size dengan pendekatan letterbox.
    Pada data primer dimana gambar memiliki aspect ratio 1:1, padding otomatis = 0.
    Sedangkan pada data sekunder dimana gambar memiliki aspect ratio yang beragam, 
    padding ditambahkan agar gambar hasil pemerataan tetap sesuai bentuk aslinya
    """
    # mengambil ukuran asli dari gambar untuk menghitung faktor skala berdasarkan sisi terpanjang sebagai ukuran terbaru
    height, width = img.shape[:2]
    scale = target_size / max(height, width)
    new_width, new_height = int(round(width * scale)), int(round(height * scale))

    # Interpolasi berdasarkan arah resize
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    img_resized = cv2.resize(img, (new_width, new_height), interpolation=interp)

    # Hitung padding
    padding_width = target_size - new_width
    padding_height = target_size - new_height
    top, bottom = padding_height // 2, padding_height - padding_height // 2
    left, right = padding_width // 2, padding_width - padding_width // 2

    # Membuat padding
    img_padded = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=pad_color
    )

    # metadata hasil letterbox untuk keperluan memantau hasil preprocessing
    metadata = {
        "original_size": [width, height],
        "scale": scale,
        "pad_left": left,
        "pad_right": right,
        "pad_top": top,
        "pad_bottom": bottom,
        "new_size_before_pad": [new_width, new_height]
    }
    return img_padded, metadata

def process_dataset(input_dir, output_dir, target_size=640, source_label="unknown"):
    """
    Fungsi ini memproses satu folder gambar sekaligus dengan membaca semua gambar di input_dir, 
    memproses fungsi letterbox, menyimpan hasilnya ke output_dir, lalu mengumpulkan metadata tiap gambar.
    """
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Folder input tidak ditemukan: {input_dir}")
    
    os.makedirs(output_dir, exist_ok=True)
    metadata_all = []

    valid_ext = ('.jpg')
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_ext)]

    for fname in files:
        img_path = os.path.join(input_dir, fname)
        img = cv2.imread(img_path)

        if img is None:
            print(f"Gagal membaca: {fname}, dilewati")
            continue

        img_processed, meta = letterbox_resize(img, target_size)

        # Simpan gambar hasil
        out_path = os.path.join(output_dir, fname)
        cv2.imwrite(out_path, img_processed)

        meta["filename"] = fname
        meta["source"] = source_label
        metadata_all.append(meta)

    return metadata_all

INPUT_PRIMER   = BASE_DIR / "dataset_primer"
INPUT_SEKUNDER = BASE_DIR / "dataset_sekunder"
OUTPUT_DIR     = BASE_DIR / "data_processed"

# Menjalankan kedua fungsi letterbox_resize dan process_dataset
meta_primer = process_dataset(
    # "dataset_primer/", "data_processed/",
    INPUT_PRIMER, OUTPUT_DIR,
    target_size=640, source_label="primer"
)

meta_sekunder = process_dataset(
    # "dataset_sekunder/", "data_processed",
    INPUT_SEKUNDER, OUTPUT_DIR,
    target_size=640, source_label="sekunder"
)

# Menyimpan metadata gabungan
all_metadata = meta_primer + meta_sekunder
with open(OUTPUT_DIR / "resize_metadata.json", "w") as f:
    json.dump(all_metadata, f, indent=2)

print(f"Total diproses: {len(all_metadata)} gambar")

def validate_letterbox_output(output_dir, target_size=640):
    """Memastikan semua gambar hasil sudah tepat 640x640"""
    files = [f for f in os.listdir(output_dir) if f.lower().endswith(('.jpg'))]
    errors = []
    
    for fname in files:
        img = cv2.imread(os.path.join(output_dir, fname))
        if img.shape[0] != target_size or img.shape[1] != target_size:
            errors.append(fname)
    
    if errors:
        print(f"Ditemukan {len(errors)} gambar dengan ukuran tidak sesuai: {errors}")
    else:
        print(f"Semua {len(files)} gambar sudah valid {target_size}x{target_size}")

validate_letterbox_output(OUTPUT_DIR, 640)