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


def main() -> int:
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
