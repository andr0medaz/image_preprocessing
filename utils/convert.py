"""
File ini berisi utilitas untuk konversi gambar ke .jpg yang dibutuhkan untuk menyamakan extension file data sekunder
dengan spec file sebagai berikut :
- Struktur subfolder (folder tiap kelas) dipertahankan.
- Data asli tidak diubah, hasil ditulis ke folder tujuan.
- File yang isinya sudah JPEG disalin apa adanya (tanpa re-encode).
- Gambar transparan (PNG/WebP/GIF/AVIF) diberi latar putih.
"""
import shutil
from pathlib import Path

from PIL import Image, ImageOps
import pillow_jxl  # noqa: F401  -> mendaftarkan dukungan .jxl ke Pillow

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif", ".jxl", ".bmp", ".tif", ".tiff"}


def to_rgb(im: Image.Image) -> Image.Image:
    """Ubah mode apa pun ke RGB; transparansi ditimpa latar putih."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        return bg
    return im.convert("RGB")


def convert_image(src: Path, dst: Path, quality: int = 95) -> str:
    """Konversi SATU gambar ke .jpg. Mengembalikan 'copied' atau 'converted'."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        if im.format == "JPEG":
            shutil.copy2(src, dst)
            return "copied"
        im.seek(0)                        # GIF/WebP animasi: ambil frame pertama
        im = ImageOps.exif_transpose(im)  # terapkan orientasi EXIF jika ada
        to_rgb(im).save(dst, "JPEG", quality=quality, subsampling=0, optimize=True)
        return "converted"


def convert_folder(src_dir, dst_dir, quality: int = 95) -> dict:
    """Konversi SEMUA gambar di src_dir (rekursif) ke dst_dir. Mengembalikan ringkasan."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    files = sorted(p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    summary = {"total": len(files), "copied": 0, "converted": 0, "failed": []}

    for src in files:
        dst = dst_dir / src.relative_to(src_dir).with_suffix(".jpg")
        try:
            summary[convert_image(src, dst, quality)] += 1
        except Exception as e:
            summary["failed"].append((src, repr(e)))
    return summary


def print_report(src_dir, dst_dir, summary: dict) -> None:
    """Cetak ringkasan + perbandingan jumlah file per subfolder."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    print(f"Total file sumber : {summary['total']}")
    print(f"Disalin (JPEG asli): {summary['copied']}")
    print(f"Dikonversi        : {summary['converted']}")
    print(f"Gagal             : {len(summary['failed'])}")
    for p, err in summary["failed"]:
        print(f"  - {p}: {err}")

    print("\nJumlah per kelas (sumber -> hasil):")
    for d in sorted(x for x in src_dir.iterdir() if x.is_dir()):
        n_src = sum(1 for p in d.iterdir() if p.suffix.lower() in EXTS)
        n_dst = len(list((dst_dir / d.name).glob("*.jpg"))) if (dst_dir / d.name).exists() else 0
        flag = "" if n_src == n_dst else "  <-- TIDAK SAMA"
        print(f"  {d.name:20s} {n_src:4d} -> {n_dst:4d}{flag}")

# jika langsung run dari file ini bisa menggunakan "python -m utils.convert", namun tidak disarankan run secara langsung
def main():
    src = r"D:\07_Riset\source_code\scrapping_manual"
    dst = r"D:\07_Riset\source_code\scrapping_manual_jpg_2"
    summary = convert_folder(src, dst, quality=95)
    print_report(src, dst, summary)


if __name__ == "__main__":
    main()