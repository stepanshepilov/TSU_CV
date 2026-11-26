"""Готовит «плохое» изображение для лабораторной работы 4.

Источник: тестовый кадр «Cameraman» из пакета scikit-image (skimage/data/camera.png),
распространяется без ограничений авторского права. Чистая копия сохраняется как эталон
для оценки качества восстановления.

Дефекты, моделирующие старый плохой снимок:
  * расфокус — гауссово размытие σ = 1.3;
  * шум матрицы — аддитивный гауссов шум σ = 12;
  * битые пиксели и пыль — импульсный шум «соль и перец», 5 %;
  * царапины — 5 тонких светлых и тёмных линий через весь кадр.
"""
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCE = Path("/opt/anaconda3/lib/python3.12/site-packages/skimage/data/camera.png")

DATA.mkdir(exist_ok=True)
clean_path = DATA / "camera_clean.png"
if not clean_path.exists():
    shutil.copy(SOURCE, clean_path)

clean = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
height, width = clean.shape
rng = np.random.default_rng(9)

bad = cv2.GaussianBlur(clean.astype(np.float64), (0, 0), 1.3)
bad += rng.normal(0, 12, bad.shape)

impulse = rng.random(bad.shape)
bad[impulse < 0.025] = 0
bad[impulse > 0.975] = 255

for _ in range(5):
    x0 = int(rng.integers(20, width - 20))
    x1 = x0 + int(rng.integers(-40, 40))
    cv2.line(bad, (x0, 0), (x1, height - 1), float(rng.choice([230, 25])), 1)

bad = np.clip(np.round(bad), 0, 255).astype(np.uint8)
cv2.imwrite(str(DATA / "camera_bad.png"), bad)
print(f"saved: {DATA / 'camera_bad.png'}, PSNR к эталону {cv2.PSNR(bad, clean):.2f} дБ")
