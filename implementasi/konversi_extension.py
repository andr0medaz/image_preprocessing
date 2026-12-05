from pathlib import Path
from utils.convert import convert_folder, print_report

# Versi Path Absolut
# SOURCE = Path(r"D:\07_Riset\source_code\scrapping_manual")
# DESTINATION = Path(r"D:\07_Riset\source_code\scrapping_manual_jpg")

# Versi Path Relatif
BASE_DIR = Path(__file__).resolve().parent        # .../preprocessing/implementasi
SOURCE = BASE_DIR / "scrapping_manual"
DESTINATION = BASE_DIR / "scrapping_manual_jpg"

if not SOURCE.is_dir():
    raise FileNotFoundError(f"Folder sumber tidak ditemukan: {SOURCE}")

summary = convert_folder(SOURCE, DESTINATION)
print_report(SOURCE, DESTINATION, summary)