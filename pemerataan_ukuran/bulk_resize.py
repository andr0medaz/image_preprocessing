import cv2
import os
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent   # .../preprocessing/pemerataan_ukuran

VALID_EXT = ('.jpg')


def letterbox_resize(img, target_size=640, pad_color=(114, 114, 114)):
    """
    Fungsi ini melakukan resize gambar ke target_size x target_size dengan pendekatan letterbox.
    Pada data primer dimana gambar memiliki aspect ratio 1:1, padding otomatis = 0.
    Sedangkan pada data sekunder dimana gambar memiliki aspect ratio yang beragam,
    padding ditambahkan agar gambar hasil pemerataan tetap sesuai bentuk aslinya
    """
    height, width = img.shape[:2]
    scale = target_size / max(height, width)
    new_width, new_height = int(round(width * scale)), int(round(height * scale))

    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    img_resized = cv2.resize(img, (new_width, new_height), interpolation=interp)

    padding_width = target_size - new_width
    padding_height = target_size - new_height
    top, bottom = padding_height // 2, padding_height - padding_height // 2
    left, right = padding_width // 2, padding_width - padding_width // 2

    img_padded = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=pad_color
    )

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


def list_images(root_dir):
    """Mengambil semua file gambar di root_dir beserta seluruh subfoldernya (rekursif)."""
    root_dir = Path(root_dir)
    return sorted(
        p for p in root_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXT
    )


def process_dataset(input_dir, output_dir, target_size=640, source_label="unknown", written=None):
    """
    Fungsi ini memproses satu folder dataset beserta subfoldernya (mis. per kelas tanaman),
    memproses fungsi letterbox, menyimpan hasilnya ke output_dir dengan struktur subfolder
    yang sama, lalu mengumpulkan metadata tiap gambar.

    `written` adalah set path output yang sudah ditulis, dipakai bersama antar pemanggilan
    agar file primer dan sekunder dengan nama sama tidak saling menimpa.
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Folder input tidak ditemukan: {input_dir}")

    if written is None:
        written = set()

    metadata_all = []
    files = list_images(input_dir)
    print(f"[{source_label}] ditemukan {len(files)} gambar di {input_dir}")

    for img_path in files:
        rel_path = img_path.relative_to(input_dir)        # mis. 0_brotowali/img001.jpg
        class_name = rel_path.parts[0] if len(rel_path.parts) > 1 else ""

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Gagal membaca: {rel_path}, dilewati")
            continue

        img_processed, meta = letterbox_resize(img, target_size)

        # Simpan gambar hasil dengan struktur subfolder yang sama
        out_path = output_dir / rel_path
        if out_path in written:
            # Nama file bentrok dengan file dari sumber lain -> beri prefix sumber
            out_path = out_path.with_name(f"{source_label}_{out_path.name}")
            print(f"Nama file bentrok: {rel_path}, disimpan sebagai {out_path.name}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_path), img_processed):
            print(f"Gagal menyimpan: {out_path}")
            continue
        written.add(out_path)

        meta["filename"] = img_path.name
        meta["class"] = class_name
        meta["input_path"] = rel_path.as_posix()
        meta["output_path"] = out_path.relative_to(output_dir).as_posix()
        meta["source"] = source_label
        metadata_all.append(meta)

    return metadata_all


def validate_letterbox_output(output_dir, target_size=640):
    """Memastikan semua gambar hasil (termasuk di subfolder) sudah tepat target_size x target_size"""
    output_dir = Path(output_dir)
    files = list_images(output_dir)
    errors = []

    for path in files:
        img = cv2.imread(str(path))
        if img is None or img.shape[0] != target_size or img.shape[1] != target_size:
            errors.append(path.relative_to(output_dir).as_posix())

    if errors:
        print(f"Ditemukan {len(errors)} gambar tidak valid / ukuran tidak sesuai: {errors}")
    else:
        print(f"Semua {len(files)} gambar sudah valid {target_size}x{target_size}")


INPUT_PRIMER   = BASE_DIR / "dataset_primer"
INPUT_SEKUNDER = BASE_DIR / "dataset_sekunder"
OUTPUT_DIR     = BASE_DIR / "data_processed"

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    written = set()

    meta_primer = process_dataset(
        INPUT_PRIMER, OUTPUT_DIR,
        target_size=640, source_label="primer", written=written
    )

    meta_sekunder = process_dataset(
        INPUT_SEKUNDER, OUTPUT_DIR,
        target_size=640, source_label="sekunder", written=written
    )

    # Menyimpan metadata gabungan
    all_metadata = meta_primer + meta_sekunder
    with open(OUTPUT_DIR / "resize_metadata.json", "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, indent=2)

    print(f"Total diproses: {len(all_metadata)} gambar")

    validate_letterbox_output(OUTPUT_DIR, 640)