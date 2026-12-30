#!/usr/bin/env python3
"""
Tam çevrimdışı dağıtım paketi üretir (Windows).

NE ÜRETİR
---------
    YOLO_Etiketleyici_<surum>/
        YOLO_Etiketleyici.exe
        BASLAT.bat                 <- ilk açılışta GPU denetimi, sonra program
        runtime/
            python/                <- taşınabilir Python + torch + ultralytics
            weights/               <- yolov8n/s/m.pt, mobile_sam.pt
            ultralytics_cfg/       <- yazılabilir ayar klasörü (ağ denemesi yok)
            wheels/cuda/           <- NVIDIA varsa torch'u yükselten tekerlekler
        OKUBENI.txt

Bu ağacın tamamı kopyalanabilir: hedef makinede kurulum, yönetici yetkisi ve
internet GEREKMEZ.

NEDEN TAŞINABİLİR PYTHON, VENV DEĞİL
------------------------------------
Sanal ortamlar taşınabilir değildir: pyvenv.cfg ve Scripts/*.exe içinde
oluşturuldukları makinenin mutlak yolları gömülüdür, başka bilgisayara
kopyalanınca "No module named encodings" ile düşerler. Python'un resmi
"embeddable package" zip'i ise tam olarak bunun için vardır — yolları
göreceldir. Paketleri `pip install --target` ile yanına koyup `._pth`
dosyasından o klasörü arama yoluna ekliyoruz.

NEDEN CPU TORCH + AYRI CUDA TEKERLEKLERİ
----------------------------------------
CUDA'lı torch tek başına ~2.5 GB, CPU sürümü ~250 MB. Hedef makinelerin bir
kısmında NVIDIA kartı var, bir kısmında yok. İki ayrı paket dağıtmak yerine
pakete CPU torch'u kuruyor, CUDA tekerleklerini `runtime/wheels/cuda` altında
taşıyoruz; BASLAT.bat ilk açılışta NVIDIA sürücüsünü görürse onları
`pip install --no-index` ile (yani ağa çıkmadan) kuruyor. Tek arşiv, iki
donanım.

KULLANIM
--------
    python tools\\make_bundle.py                 # CPU + CUDA tekerlekleri
    python tools\\make_bundle.py --no-cuda       # yalnızca CPU (~1 GB)
    python tools\\make_bundle.py --zip           # sonunda arşivle
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Taşınabilir Python. 3.12 bilinçli: torch'un Windows tekerlekleri 3.13 için
# bir dönem gecikmeli yayınlandı, 3.12 güvenli taban.
PY_VERSION = "3.12.8"
PY_EMBED_URL = (f"https://www.python.org/ftp/python/{PY_VERSION}/"
                f"python-{PY_VERSION}-embed-amd64.zip")
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"

# Eğitim ve maske için gereken paketler. Sürümler üst sınırlı: bir üst ana
# sürüm ikili uyumluluğu bozup "kurulum başarılı ama çalışmıyor" durumuna
# yol açabiliyor.
TRAIN_PACKAGES = [
    "ultralytics>=8.3,<9",
    "torch>=2.2,<3",
    "torchvision>=0.17,<1",
    "opencv-python-headless>=4.8,<6",
    "pillow>=10,<12",
    "numpy>=1.24,<3",
]

CUDA_INDEX = "https://download.pytorch.org/whl/cu121"
CUDA_PACKAGES = ["torch>=2.2,<3", "torchvision>=0.17,<1"]

# Çevrimdışı eğitim için önceden indirilecek ağırlıklar.
WEIGHT_URLS = {
    "yolov8n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
    "yolov8s.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt",
    "yolov8m.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt",
    "mobile_sam.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/mobile_sam.pt",
    "yolov8n-seg.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt",
    "yolov8s-seg.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-seg.pt",
}

# ultralytics çizim yaparken bu fontu indirmeye çalışır; önceden koyuyoruz.
FONT_URL = "https://ultralytics.com/assets/Arial.ttf"


def log(message: str) -> None:
    print(f"  {message}", flush=True)


def step(message: str) -> None:
    print(f"\n=== {message} ===", flush=True)


def download(url: str, target: str) -> None:
    if os.path.isfile(target) and os.path.getsize(target) > 0:
        log(f"zaten var, atlandi: {os.path.basename(target)}")
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    log(f"indiriliyor: {url}")
    gecici = target + ".indiriliyor"
    with urllib.request.urlopen(url, timeout=120) as cevap, \
            open(gecici, "wb") as dosya:
        shutil.copyfileobj(cevap, dosya)
    os.replace(gecici, target)
    log(f"tamam: {os.path.basename(target)} "
        f"({os.path.getsize(target) / 1048576:.1f} MB)")


def run(command, **kwargs) -> None:
    log("$ " + " ".join(str(c) for c in command))
    sonuc = subprocess.run(command, **kwargs)
    if sonuc.returncode != 0:
        raise SystemExit(f"Komut basarisiz (cikis {sonuc.returncode})")


def make_portable_python(runtime_dir: str, cache_dir: str) -> str:
    """Taşınabilir Python'u kurar ve python.exe yolunu döndürür."""
    py_dir = os.path.join(runtime_dir, "python")
    py_exe = os.path.join(py_dir, "python.exe")
    if os.path.isfile(py_exe):
        log("tasinabilir python zaten kurulu")
        return py_exe

    zip_path = os.path.join(cache_dir, os.path.basename(PY_EMBED_URL))
    download(PY_EMBED_URL, zip_path)

    os.makedirs(py_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as arsiv:
        arsiv.extractall(py_dir)

    # ._pth dosyası embeddable Python'un arama yolunu belirler. Varsayılan hâli
    # site-packages'i KAPALI tutar; 'import site' satırını ve paket klasörünü
    # eklemezsek pip ile kurulan hiçbir şey görünmez.
    for ad in os.listdir(py_dir):
        if ad.endswith("._pth"):
            yol = os.path.join(py_dir, ad)
            with open(yol, "r", encoding="utf-8") as dosya:
                satirlar = [s.rstrip("\n") for s in dosya]
            gerekli = ["Lib\\site-packages", "..\\..", "import site"]
            for giris in gerekli:
                if giris not in satirlar:
                    satirlar.append(giris)
            satirlar = [s[1:] if s.startswith("#import site") else s
                        for s in satirlar]
            with open(yol, "w", encoding="utf-8") as dosya:
                dosya.write("\n".join(satirlar) + "\n")
            log(f"{ad} duzenlendi")

    get_pip = os.path.join(cache_dir, "get-pip.py")
    download(GET_PIP_URL, get_pip)
    run([py_exe, get_pip, "--no-warn-script-location"])
    return py_exe


def install_packages(py_exe: str, packages, extra_args=()) -> None:
    run([py_exe, "-m", "pip", "install", "--no-warn-script-location",
         *extra_args, *packages])


def fetch_cuda_wheels(py_exe: str, runtime_dir: str) -> None:
    """CUDA torch tekerleklerini indirir ama KURMAZ."""
    hedef = os.path.join(runtime_dir, "wheels", "cuda")
    os.makedirs(hedef, exist_ok=True)
    if any(ad.endswith(".whl") for ad in os.listdir(hedef)):
        log("cuda tekerlekleri zaten indirilmis")
        return
    run([py_exe, "-m", "pip", "download", "--dest", hedef,
         "--index-url", CUDA_INDEX, *CUDA_PACKAGES])


def fetch_weights(runtime_dir: str) -> None:
    hedef = os.path.join(runtime_dir, "weights")
    for ad, url in WEIGHT_URLS.items():
        try:
            download(url, os.path.join(hedef, ad))
        except Exception as hata:
            log(f"UYARI: {ad} indirilemedi ({hata}). "
                "Cevrimdisi makinede o model kullanilamaz.")


def prepare_config(runtime_dir: str) -> None:
    """
    ultralytics'in yazılabilir ayar klasörünü hazırlar.

    Boş bırakılırsa ultralytics kullanıcı profiline yazmaya çalışır ve font
    indirir; kapalı ağda bu uzun zaman aşımı demektir.
    """
    cfg = os.path.join(runtime_dir, "ultralytics_cfg")
    os.makedirs(cfg, exist_ok=True)
    try:
        download(FONT_URL, os.path.join(cfg, "Arial.ttf"))
    except Exception as hata:
        log(f"UYARI: Arial.ttf indirilemedi ({hata})")


LAUNCHER = r'''@echo off
REM ============================================================
REM  YOLO Etiketleyici - baslatici
REM  Ilk acilista NVIDIA karti varsa torch'u CUDA surumune yukseltir.
REM  Bu islem AG KULLANMAZ: tekerlekler paketin icinde.
REM ============================================================
setlocal
cd /d "%~dp0"

set ISARET=runtime\.gpu_denetlendi
if exist "%ISARET%" goto :calistir

echo Ilk acilis: donanim denetleniyor...
where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo   NVIDIA karti bulunamadi - CPU surumu kullanilacak.
    echo cpu> "%ISARET%"
    goto :calistir
)

if not exist "runtime\wheels\cuda" (
    echo   NVIDIA karti var ama CUDA tekerlekleri pakette yok.
    echo cpu> "%ISARET%"
    goto :calistir
)

echo   NVIDIA karti bulundu - GPU surumu kuruluyor (birkac dakika)...
runtime\python\python.exe -m pip install --no-index --find-links runtime\wheels\cuda --upgrade torch torchvision
if errorlevel 1 (
    echo   GPU kurulumu basarisiz - CPU surumuyle devam ediliyor.
    echo cpu> "%ISARET%"
) else (
    echo   GPU surumu kuruldu.
    echo gpu> "%ISARET%"
)

:calistir
start "" "%~dp0YOLO_Etiketleyici.exe" %*
'''

README = '''YOLO Etiketleyici - tam cevrimdisi paket
=======================================

KURULUM YOK. Bu klasoru oldugu gibi kopyalayin ve BASLAT.bat'a cift tiklayin.
Internet, yonetici yetkisi ve Python kurulumu GEREKMEZ.

Ilk acilis
----------
BASLAT.bat ilk calistiginda NVIDIA ekran karti arar. Bulursa paketin
icindeki CUDA tekerleklerinden GPU surumunu kurar (birkac dakika, ag
kullanmaz). Bulamazsa CPU surumuyle devam eder. Bu denetim bir kez yapilir.

Ne nerede
---------
  YOLO_Etiketleyici.exe   program
  BASLAT.bat              bunu calistirin
  runtime/python/          tasinabilir Python (torch, ultralytics)
  runtime/weights/         temel modeller - indirme yok
  runtime/wheels/cuda/     GPU yukseltmesi icin tekerlekler

Calistigini dogrulama
---------------------
  YOLO_Etiketleyici.exe --selftest
Arayuz acmadan butun bilesenleri denetler ve yanina oz_denetim.txt yazar.

Is akisi
--------
  1. Resim klasorunu acin, siniflari tanimlayin.
  2. Bir miktar resmi elle etiketleyin (en az 10 resim, her sinifta 5 ornek).
  3. Yapay Zeka -> Otomatik Etiketle: model egitilir, kalan resimler
     tahminle doldurulur, supheli olanlar inceleme kuyruguna girer.
  4. Isaretli resimleri gozden gecirip duzeltin, adim 3'u tekrarlayin.

Segmentation
------------
  Yapay Zeka -> Kutulardan Maske Uret
Mevcut dikdortgenleriniz SAM ile poligon maskeye cevrilir. Kutular silinmez;
maskeler ayni .txt dosyasina eklenir, istediginizde tespit verisine
donebilirsiniz.
'''


def main() -> int:
    parser = argparse.ArgumentParser(description="Cevrimdisi paket uretir")
    parser.add_argument("--out", default="", help="cikti klasoru")
    parser.add_argument("--no-cuda", action="store_true",
                        help="CUDA tekerleklerini indirme (~1 GB daha kucuk)")
    parser.add_argument("--no-weights", action="store_true",
                        help="temel agirliklari indirme")
    parser.add_argument("--zip", action="store_true", help="sonunda arsivle")
    parser.add_argument("--exe", default="",
                        help="hazir exe yolu (varsayilan: dist altinda aranir)")
    args = parser.parse_args()

    if os.name != "nt":
        print("UYARI: bu betik Windows paketi uretir; baska isletim sisteminde "
              "indirilen tekerlekler hedef makinede calismaz.")

    from app import __version__

    out_dir = args.out or os.path.join(ROOT, "paket",
                                       f"YOLO_Etiketleyici_{__version__}")
    cache_dir = os.path.join(ROOT, "paket", "_indirilenler")
    runtime_dir = os.path.join(out_dir, "runtime")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    step("1/6  Tasinabilir Python")
    py_exe = make_portable_python(runtime_dir, cache_dir)

    step("2/6  Egitim paketleri (CPU)")
    install_packages(py_exe, TRAIN_PACKAGES)

    if not args.no_cuda:
        step("3/6  CUDA tekerlekleri (indiriliyor, kurulmuyor)")
        fetch_cuda_wheels(py_exe, runtime_dir)
    else:
        step("3/6  CUDA tekerlekleri atlandi")

    if not args.no_weights:
        step("4/6  Temel agirliklar")
        fetch_weights(runtime_dir)
        prepare_config(runtime_dir)
    else:
        step("4/6  Agirliklar atlandi")

    step("5/6  Program dosyalari")
    exe_src = args.exe or os.path.join(ROOT, "dist", "YOLO_Etiketleyici.exe")
    if os.path.isfile(exe_src):
        shutil.copy2(exe_src, os.path.join(out_dir, "YOLO_Etiketleyici.exe"))
        log("exe kopyalandi")
    else:
        log(f"UYARI: exe bulunamadi ({exe_src}). Once EXE3.bat calistirin.")

    with open(os.path.join(out_dir, "BASLAT.bat"), "w",
              encoding="utf-8") as dosya:
        dosya.write(LAUNCHER)
    with open(os.path.join(out_dir, "OKUBENI.txt"), "w",
              encoding="utf-8") as dosya:
        dosya.write(README)
    log("BASLAT.bat ve OKUBENI.txt yazildi")

    step("6/6  Ozet")
    toplam = 0
    for kok, _, dosyalar in os.walk(out_dir):
        for ad in dosyalar:
            toplam += os.path.getsize(os.path.join(kok, ad))
    log(f"paket boyutu: {toplam / 1073741824:.2f} GB")
    log(f"klasor: {out_dir}")

    if args.zip:
        step("Arsivleniyor (birkac dakika)")
        arsiv = shutil.make_archive(out_dir, "zip",
                                    os.path.dirname(out_dir),
                                    os.path.basename(out_dir))
        log(f"arsiv: {arsiv} "
            f"({os.path.getsize(arsiv) / 1073741824:.2f} GB)")

    print("\nTAMAM. Hedef makineye klasoru kopyalayip BASLAT.bat'i calistirin.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
