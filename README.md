<p align="center">
  <img src="assets/alur_preprocessing_data.png" width="400" alt="Banner">
</p>

<h1 align="center">Preprocessing Image for Training YOLO</h1>

## Deskripsi
Repositori ini berisi source code yang digunakan untuk preprocessing dataset gambar. Tidak semua bagian preprocessing dilakukan menggunakan code, seperti pada tahap pelabelan data yang menggunakan tools label studio

## Instalasi
1. Clone repository ini
2. Gunakan venv (disarankan menggunakan micromamba)
3. Gunakan command berikut setelah melakukan instalasi micromamba
   ```bash
   micromamba create -f environment.yml
   micromamba activate preprocessing_env
   ```
4. Verifikasi hasil instalasi
   ```bash
   python -c "import cv2, ultralytics, albumentations, pandas, sklearn, yaml, tqdm; print(cv2.__version__, albumentations.__version__)"
   pip check
   ```
   Expected Output :
   4.14.0 2.5.1
   No broken requirements found.
5. Selesai



versi : 0.2