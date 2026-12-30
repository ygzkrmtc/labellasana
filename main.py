#!/usr/bin/env python3
"""
YOLOv8 Etiketleme Aracı - giriş noktası.

Çalıştırma:
    python main.py
"""

import os
import sys

# ---------------------------------------------------------------------------
# YÜKLEME SIRASI ÖNEMLİ: onnxruntime'ın yerel (C++) kütüphanesi, Qt yüklendikten
# SONRA açılmaya çalışıldığında bazı Windows kurulumlarında
#     "DLL load failed ... A dynamic link library (DLL) initialization
#      routine failed"
# hatası verir; aynı içe aktarma Qt'siz bir kabukta sorunsuz çalışır. Sorun
# paketin kendisinde değil, Qt'nin DLL arama yolunu değiştirmesindedir.
# Bu yüzden yerel kütüphaneleri Qt'den ÖNCE yüklüyoruz.
#
# Hata burada yutulur; gerçek sebep app/inference.py tarafından kaydedilir ve
# "Yapay Zekâ → Kurulum Durumu" penceresinde gösterilir.
# (cv2 bilerek burada değil: opencv-python'un tam sürümü kendi Qt eklentilerini
#  taşır ve Qt'den önce yüklenirse arayüzü bozabilir.)
# ---------------------------------------------------------------------------
for _preload in ("numpy", "onnxruntime"):
    try:
        __import__(_preload)
    except Exception:
        pass

from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

# HiDPI ayarları QApplication oluşturulmadan ÖNCE verilmelidir.
QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

# Betik başka bir dizinden çalıştırılsa da 'app' paketi bulunabilsin.
# (PyInstaller ile paketlendiğinde modüller arşivin içindedir, ek yol gerekmez.)
if not getattr(sys, "frozen", False):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import __version__  # noqa: E402
from app.main_window import MainWindow  # noqa: E402


def install_error_handler() -> None:
    """
    Beklenmeyen bir hatayı KULLANICIYA gösterir.

    Qt, bir sinyal işleyicisinde (buton tıklaması gibi) oluşan istisnayı
    yakalayıp yutar: program çalışmaya devam eder, buton hiçbir şey yapmamış
    gibi görünür. Kaynaktan çalışırken hata en azından konsola düşer, ama
    `--windowed` derlenen .exe'de konsol yoktur — kullanıcı sessiz bir
    arızayla baş başa kalır. Bu kanca, "tıklıyorum bir şey olmuyor" sınıfı
    sorunları görünür kılar.
    """
    import traceback

    from PyQt5.QtWidgets import QMessageBox

    def handler(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):        # Ctrl+C normal çıkış
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        detail = "".join(traceback.format_exception(exc_type, exc_value,
                                                    exc_traceback))
        try:
            sys.stderr.write(detail)
        except Exception:
            pass
        try:
            box = QMessageBox()
            box.setIcon(QMessageBox.Critical)
            box.setWindowTitle("Beklenmeyen hata")
            box.setText("Bir işlem tamamlanamadı. Çalışmanız kaybolmadı; "
                        "kaydetmeden önce bu mesajı bildirin.")
            box.setInformativeText(f"{exc_type.__name__}: {exc_value}")
            box.setDetailedText(detail)
            box.exec_()
        except Exception:
            pass          # arayüz de çökmüşse en azından konsola yazdık

    sys.excepthook = handler


def run_selftest(target: str = "") -> int:
    """
    Arayüz açmadan kurulumu denetler ve raporu hem ekrana hem dosyaya yazar.

    Neden gerekli: `--windowed` derlenen .exe'nin konsolu yoktur, bu yüzden
    "program açılıyor" ile "program çalışıyor" aynı şey değildir. Özellikle
    onnxruntime exe'ye doğru gömülmediğinde pencere sorunsuz açılır, hata
    ancak kullanıcı model yüklemeye çalışınca ortaya çıkar. Bu mod, derleme
    biter bitmez bunu kanıtlamak içindir.

    Çıkış kodu: 0 = zorunlu bileşenlerin hepsi yerinde.
    """
    import platform
    import traceback

    satirlar = []

    def yaz(metin=""):
        satirlar.append(metin)

    yaz("YOLO Etiketleyici - oz denetim")
    yaz("=" * 56)
    yaz(f"surum        : {__version__}")
    yaz(f"python       : {sys.version.split()[0]}")
    yaz(f"platform     : {platform.platform()}")
    yaz(f"paketlenmis  : {'evet (.exe)' if getattr(sys, 'frozen', False) else 'hayir (kaynak)'}")
    if getattr(sys, "frozen", False):
        yaz(f"calisma dizini: {getattr(sys, '_MEIPASS', '?')}")
    yaz()

    zorunlu_eksik = []

    def dene(ad, zorunlu, aciklama=""):
        try:
            modul = __import__(ad)
        except Exception as hata:
            durum = "EKSIK" if zorunlu else "yok"
            yaz(f"[{durum:5}] {ad:12} {type(hata).__name__}: {hata}")
            if zorunlu:
                zorunlu_eksik.append(ad)
            return None
        surum = getattr(modul, "__version__", "?")
        yaz(f"[TAMAM] {ad:12} {surum}  {aciklama}")
        return modul

    yaz("Bilesenler")
    yaz("-" * 56)
    dene("PyQt5", True)
    dene("numpy", True)
    dene("cv2", False, "(goruntu iyilestirme, manyetik kutu)")
    ort = dene("onnxruntime", False, "(model ile on-etiketleme)")
    yaz()

    yaz("Model ile tahmin (predict)")
    yaz("-" * 56)
    if ort is None:
        yaz("[HAYIR] onnxruntime yuklenemedi - 'Yapay Zeka' menusu pasif olacak.")
        zorunlu_eksik.append("onnxruntime")
    else:
        try:
            saglayicilar = ort.get_available_providers()
            yaz(f"[TAMAM] saglayicilar: {', '.join(saglayicilar)}")
            # Gercek bir oturum kurulabiliyor mu: DLL yuklendi demek yetmez.
            import numpy as _np
            from app import inference as _inf
            kutu = _inf.letterbox(_np.zeros((64, 48, 3), dtype=_np.uint8), 64)
            yaz(f"[TAMAM] on-isleme calisiyor (cikti {kutu[0].shape})")
        except Exception:
            yaz("[HATA ] onnxruntime yuklendi ama kullanilamiyor:")
            for satir in traceback.format_exc().splitlines():
                yaz("        " + satir)
            zorunlu_eksik.append("onnxruntime-kullanim")
    yaz()

    yaz("Model egitimi (train)")
    yaz("-" * 56)
    yaz("Not: egitim .exe'nin icinde DEGIL, ayri bir Python ortaminda")
    yaz("     alt surec olarak calisir (torch/ultralytics ~2 GB'tir).")
    try:
        from app import segmentation, training
        gomulu = training.bundled_python()
        yaz(f"[{'TAMAM' if gomulu else 'YOK  '}] tasinabilir ortam: "
            + (gomulu or "yok (makinedeki Python'lar taranacak)"))
        yorumlayici, adaylar = training.discover_training_python("")
        if yorumlayici:
            yaz("[TAMAM] egitim ortami: "
                + training.describe_training_source(yorumlayici))
            yaz(f"        {yorumlayici}")
        else:
            yaz("[YOK  ] ultralytics'li bir ortam bulunamadi.")
            yaz(f"        kurulum yapilabilecek {len(adaylar)} Python bulundu;")
            yaz("        'Model Egit' penceresi kurulumu teklif edecek.")
        agirlik = training.bundled_weights_dir()
        if agirlik:
            dosyalar = sorted(a for a in os.listdir(agirlik) if a.endswith(".pt"))
            yaz(f"[TAMAM] gomulu agirliklar ({len(dosyalar)}): "
                + ", ".join(dosyalar[:6]))
        else:
            yaz("[YOK  ] gomulu temel agirlik yok - egitim internet isteyecek.")
        if training.cuda_wheels_dir():
            yaz("[TAMAM] CUDA tekerlekleri pakette "
                + ("(NVIDIA karti GORULDU)" if training.has_nvidia_gpu()
                   else "(NVIDIA karti yok, CPU kullanilacak)"))
        yaz()
        yaz("Kutudan maske (segmentation)")
        yaz("-" * 56)
        if segmentation.sam_available():
            yaz("[TAMAM] SAM agirligi gomulu: "
                + os.path.basename(segmentation.resolve_sam_weight()))
        else:
            yaz("[YOK  ] SAM agirligi (mobile_sam.pt) yok;")
            yaz("        kapali agda 'Kutulardan Maske Uret' calismaz.")
    except Exception:
        yaz("[HATA ] egitim ortami taranamadi:")
        for satir in traceback.format_exc().splitlines():
            yaz("        " + satir)
    yaz()

    yaz("=" * 56)
    if zorunlu_eksik:
        yaz("SONUC: EKSIK -> " + ", ".join(zorunlu_eksik))
    else:
        yaz("SONUC: TAMAM - etiketleme ve model ile tahmin kullanilabilir.")

    rapor = "\n".join(satirlar)
    try:
        print(rapor)
    except Exception:
        pass

    if not target:
        taban = (os.path.dirname(sys.executable) if getattr(sys, "frozen", False)
                 else os.path.dirname(os.path.abspath(__file__)))
        target = os.path.join(taban, "oz_denetim.txt")
    try:
        with open(target, "w", encoding="utf-8") as dosya:
            dosya.write(rapor + "\n")
    except Exception:
        pass

    return 1 if zorunlu_eksik else 0


def main() -> int:
    # Arayüz açmadan kurulum denetimi:  YOLO_Etiketleyici.exe --selftest
    if "--selftest" in sys.argv:
        hedef = ""
        for i, deger in enumerate(sys.argv):
            if deger == "--selftest" and i + 1 < len(sys.argv):
                sonraki = sys.argv[i + 1]
                if not sonraki.startswith("-"):
                    hedef = sonraki
        return run_selftest(hedef)

    install_error_handler()
    app = QApplication(sys.argv)
    app.setApplicationName("YOLO Etiketleyici")
    app.setOrganizationName("YOLO Labeler")
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    # Komut satırından klasör verilmişse doğrudan aç:  python main.py C:\resimler
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        window.load_folder(sys.argv[1])

    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
