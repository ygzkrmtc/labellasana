"""
Kutulardan maske üretimi (box -> polygon) ve YOLO segment etiketleri.

NEDEN BU YOL
------------
Segmentation eğitimi poligon maske ister; program ise dikdörtgen çizdiriyor.
İki seçenek vardı: (a) poligon çizim kipi eklemek, (b) mevcut kutuları hazır
bir modele maskeye çevirtmek. (b) seçildi, çünkü kullanıcı etiketlemeyi
yeniden yapmıyor: elindeki kutular olduğu gibi segmentation verisine dönüyor.

Maskeyi SAM (Segment Anything) üretir. SAM'i onnxruntime'a çevirmek yerine,
eğitimle AYNI gömülü Python'da ultralytics üzerinden çalıştırıyoruz:
  - torch zaten orada, ek bağımlılık yok;
  - ONNX'e çevirme adımı ve onun kırılganlığı yok;
  - alt süreç kipi arayüzü dondurmuyor ve çıktısı satır satır izlenebiliyor.

Bu modül Qt bilmez; yalnızca yol/metin/sayı ile çalışır, bu yüzden tamamen
test edilebilir. Arayüz tarafı komutu kurar ve QProcess ile çalıştırır.

ETİKET BİÇİMİ
-------------
YOLO segment satırı:
    <sınıf> x1 y1 x2 y2 ... xn yn        (hepsi 0-1 arası, en az 3 nokta)
Tespit (detection) satırı ise 4 sayı taşır:
    <sınıf> xc yc w h
Aynı klasörde ikisi karışabilir; `is_segment_line` sayı adedine bakarak ayırır.
Bu ayrım şart: karışık bir klasörü yanlış okumak sessizce bozuk veri üretir.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

from . import training, yolo_io

# Alt sürecin çıktısındaki işaretler
MARK_DONE = "MASK_DONE::"
MARK_FILE = "MASK_FILE::"
MARK_ERROR = "MASK_ERROR::"

# Varsayılan SAM ağırlığı. MobileSAM bilinçli tercih: vit_b ~360 MB, mobile_sam
# ~40 MB ve kutu istemiyle (bbox prompt) kalitesi bu iş için yeterli. Paketin
# boyutu doğrudan dağıtılabilirliği etkiliyor.
DEFAULT_SAM_WEIGHT = "mobile_sam.pt"

# Bir maskeyi kaç noktaya indirgeyelim. Çok nokta dosyayı şişirir ve eğitimi
# hızlandırmaz; çok az nokta ince detayı kaybeder.
MAX_POINTS = 64
MIN_POINTS = 3


# --------------------------------------------------------------- biçim
def is_segment_line(values: Sequence[float]) -> bool:
    """
    Satır poligon mu, kutu mu?

    Kutu tam 4 sayı taşır. Poligon en az 3 nokta = 6 sayı taşır ve sayı adedi
    çifttir. 4 sayı asla poligon sayılmaz, yoksa her kutu iki noktalı bozuk
    bir poligon gibi okunur.
    """
    n = len(values)
    return n >= MIN_POINTS * 2 and n % 2 == 0


def parse_segment_line(line: str) -> Optional[Tuple[int, List[float]]]:
    """'sınıf x1 y1 ...' satırını (sınıf, nokta listesi) olarak ayrıştırır."""
    parts = line.split()
    if len(parts) < 1 + MIN_POINTS * 2:
        return None
    try:
        class_id = int(float(parts[0]))
        values = [float(p) for p in parts[1:]]
    except ValueError:
        return None
    if class_id < 0 or not is_segment_line(values):
        return None
    if not all(math.isfinite(v) for v in values):
        return None
    return class_id, values


def format_segment_line(class_id: int, points: Sequence[float],
                        decimals: int = 6) -> str:
    """Poligonu YOLO satırına çevirir; değerler 0-1 aralığına kırpılır."""
    kirpik = [min(1.0, max(0.0, float(v))) for v in points]
    bicim = " ".join(f"{v:.{decimals}f}" for v in kirpik)
    return f"{int(class_id)} {bicim}"


def load_segments(path: str) -> List[Tuple[int, List[float]]]:
    """Bir etiket dosyasındaki POLİGON satırlarını okur; kutuları atlar."""
    if not os.path.isfile(path):
        return []
    sonuc: List[Tuple[int, List[float]]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            kayit = parse_segment_line(line)
            if kayit:
                sonuc.append(kayit)
    return sonuc


def save_segments(path: str, items: Sequence[Tuple[int, Sequence[float]]],
                  backup: bool = True) -> None:
    """
    Poligonları etiket dosyasına yazar (atomik, isteğe bağlı yedekle).

    Boş liste boş dosya yazar — "incelendi, nesne yok" demektir ve dosyanın
    hiç olmamasından farklıdır.
    """
    if backup and os.path.isfile(path):
        yolo_io.backup_label(path)
    metin = "\n".join(format_segment_line(c, p) for c, p in items)
    yolo_io._atomic_write(path, metin + ("\n" if metin else ""))


def counts(path: str) -> Tuple[int, int]:
    """(kutu_sayısı, poligon_sayısı) — karışık dosyayı anlamak için."""
    kutular = len(yolo_io.load_raw(path))
    return kutular, len(load_segments(path))


# --------------------------------------------------------------- geometri
def simplify(points: Sequence[float], max_points: int = MAX_POINTS) -> List[float]:
    """
    Poligonu en fazla `max_points` noktaya indirger (eşit aralıklı seyreltme).

    Shapely/cv2 gerektirmez: bu modül çekirdekte, Qt'siz ve bağımlılıksız
    kalmalı ki test edilebilsin. Seyreltme kaba ama maskeler zaten SAM'den
    yoğun geliyor; amaç dosyayı makul tutmak.
    """
    nokta_sayisi = len(points) // 2
    if nokta_sayisi <= max_points:
        return [float(v) for v in points[:nokta_sayisi * 2]]
    adim = nokta_sayisi / float(max_points)
    secilen: List[float] = []
    for i in range(max_points):
        j = int(i * adim)
        secilen.extend([float(points[2 * j]), float(points[2 * j + 1])])
    return secilen


def polygon_bounds(points: Sequence[float]) -> Tuple[float, float, float, float]:
    """Poligonun sınırlayıcı kutusu (x1, y1, x2, y2), normalize."""
    xs = [float(points[i]) for i in range(0, len(points), 2)]
    ys = [float(points[i]) for i in range(1, len(points), 2)]
    return min(xs), min(ys), max(xs), max(ys)


def polygon_to_box(points: Sequence[float]) -> Tuple[float, float, float, float]:
    """Poligondan YOLO kutusu (xc, yc, w, h) — geri dönüş ve gösterim için."""
    x1, y1, x2, y2 = polygon_bounds(points)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, max(0.0, x2 - x1), max(0.0, y2 - y1)


def segments_to_boxes(items: Sequence[Tuple[int, Sequence[float]]]
                      ) -> List[Tuple[int, float, float, float, float]]:
    """Poligon etiketlerini kutu etiketlerine çevirir (kayıpsız değil)."""
    return [(c, *polygon_to_box(p)) for c, p in items]


# --------------------------------------------------------------- iş dosyası
def plan(image_paths: Sequence[str], label_dir: str,
         only_missing: bool = True) -> Dict[str, List[str]]:
    """
    Hangi resme maske üretileceğini belirler.

    Dönüş anahtarları:
      hedef    - maske üretilecek resimler (kutusu var, poligonu yok)
      atlanan  - zaten poligonu olanlar (only_missing iken)
      kutusuz  - kutu etiketi olmayanlar: SAM'e verilecek istem yok

    Kutusuz resmi hedefe koymamak bilinçli: SAM istemsiz çalıştığında tüm
    sahneyi bölümlere ayırır ve sınıfı bilinmeyen yüzlerce maske üretir —
    bu, temizlemesi etiketlemekten uzun süren bir çöp yığınıdır.
    """
    hedef: List[str] = []
    atlanan: List[str] = []
    kutusuz: List[str] = []
    for resim in image_paths:
        etiket = yolo_io.label_path_for(resim, label_dir)
        kutular, poligonlar = counts(etiket)
        if not kutular:
            kutusuz.append(resim)
        elif poligonlar and only_missing:
            atlanan.append(resim)
        else:
            hedef.append(resim)
    return {"hedef": hedef, "atlanan": atlanan, "kutusuz": kutusuz}


def write_job(project_dir: str, image_paths: Sequence[str], label_dir: str,
              sam_weight: str = "", device: str = "") -> str:
    """Alt sürecin okuyacağı iş dosyasını yazar; yolunu döndürür."""
    klasor = training.work_dir(project_dir)
    os.makedirs(klasor, exist_ok=True)
    job = {
        "images": [os.path.abspath(p) for p in image_paths],
        "label_dir": os.path.abspath(label_dir),
        "weight": sam_weight or resolve_sam_weight(),
        "device": device,
        "max_points": MAX_POINTS,
    }
    yol = os.path.join(klasor, "mask_job.json")
    yolo_io._atomic_write(yol, json.dumps(job, ensure_ascii=False, indent=2))
    return yol


def resolve_sam_weight(name: str = DEFAULT_SAM_WEIGHT) -> str:
    """Gömülü SAM ağırlığı varsa tam yolu, yoksa adı (indirmeye düşer)."""
    return training.resolve_base_model(name)


def sam_available() -> bool:
    """Çevrimdışı çalışabilir miyiz: SAM ağırlığı paketin içinde mi?"""
    return os.path.isabs(resolve_sam_weight()) and os.path.isfile(resolve_sam_weight())


MASK_SCRIPT = '''# Etiketleme Aracı tarafından üretildi - maske alt süreci
import json
import os
import sys


def to_polygon(mask_xy, width, height, max_points):
    """SAM'in piksel koordinatlı maskesini normalize YOLO poligonuna çevirir."""
    noktalar = []
    for x, y in mask_xy:
        noktalar.append(min(1.0, max(0.0, float(x) / width)))
        noktalar.append(min(1.0, max(0.0, float(y) / height)))
    adet = len(noktalar) // 2
    if adet > max_points:
        adim = adet / float(max_points)
        seyrek = []
        for i in range(max_points):
            j = int(i * adim)
            seyrek.extend([noktalar[2 * j], noktalar[2 * j + 1]])
        noktalar = seyrek
    return noktalar


def main():
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        job = json.load(handle)

    from ultralytics import SAM

    model = SAM(job["weight"])
    device = job.get("device") or None
    max_points = int(job.get("max_points", 64))
    label_dir = job["label_dir"]

    for image_path in job["images"]:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        label_path = os.path.join(label_dir, stem + ".txt")

        kutular = []
        siniflar = []
        if os.path.isfile(label_path):
            with open(label_path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    parca = line.split()
                    if len(parca) != 5:
                        continue            # poligon satiri ya da bozuk: atla
                    try:
                        sinif = int(float(parca[0]))
                        xc, yc, w, h = (float(v) for v in parca[1:])
                    except ValueError:
                        continue
                    kutular.append((sinif, xc, yc, w, h))

        if not kutular:
            print("{file_mark}" + image_path + "::0", flush=True)
            continue

        try:
            import cv2
            resim = cv2.imread(image_path)
            if resim is None:
                raise IOError("resim okunamadi")
            yukseklik, genislik = resim.shape[:2]
        except Exception:
            from PIL import Image
            with Image.open(image_path) as im:
                genislik, yukseklik = im.size

        # SAM kutu istemini PIKSEL olarak ister: xyxy
        istemler = []
        for sinif, xc, yc, w, h in kutular:
            x1 = (xc - w / 2.0) * genislik
            y1 = (yc - h / 2.0) * yukseklik
            x2 = (xc + w / 2.0) * genislik
            y2 = (yc + h / 2.0) * yukseklik
            istemler.append([x1, y1, x2, y2])
            siniflar.append(sinif)

        sonuclar = model(image_path, bboxes=istemler, device=device,
                         verbose=False)

        satirlar = []
        for sonuc in sonuclar:
            if sonuc.masks is None:
                continue
            for indeks, maske in enumerate(sonuc.masks.xy):
                if indeks >= len(siniflar) or len(maske) < 3:
                    continue
                poligon = to_polygon(maske, genislik, yukseklik, max_points)
                if len(poligon) < 6:
                    continue
                sayilar = " ".join(f"{v:.6f}" for v in poligon)
                satirlar.append(f"{siniflar[indeks]} {sayilar}")

        if satirlar:
            # Kutular korunur, poligonlar EKLENİR: geri dönüş mümkün kalsin.
            with open(label_path, "a", encoding="utf-8") as fh:
                fh.write("\\n".join(satirlar) + "\\n")
        print("{file_mark}" + image_path + "::" + str(len(satirlar)), flush=True)

    print("{done_mark}" + str(len(job["images"])), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print("{error_mark}" + str(exc), flush=True)
        sys.exit(1)
'''


def script_path(project_dir: str) -> str:
    """Maske betiğini çalışma klasörüne yazar ve yolunu döndürür."""
    klasor = training.work_dir(project_dir)
    os.makedirs(klasor, exist_ok=True)
    yol = os.path.join(klasor, "make_masks.py")
    govde = (MASK_SCRIPT
             .replace("{file_mark}", MARK_FILE)
             .replace("{done_mark}", MARK_DONE)
             .replace("{error_mark}", MARK_ERROR))
    yolo_io._atomic_write(yol, govde)
    return yol


def mask_command(python_exe: str, project_dir: str, job_path: str) -> List[str]:
    """Maske üretimi için çalıştırılacak komut."""
    return [python_exe, script_path(project_dir), job_path]


def parse_progress(line: str) -> Optional[Tuple[str, int]]:
    """'MASK_FILE::yol::adet' satırını (yol, adet) olarak çözer."""
    satir = line.strip()
    if not satir.startswith(MARK_FILE):
        return None
    govde = satir[len(MARK_FILE):]
    if "::" not in govde:
        return None
    yol, _, adet = govde.rpartition("::")
    try:
        return yol, int(adet)
    except ValueError:
        return None
