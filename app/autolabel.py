"""
Otomatik etiketleme döngüsü: az etiketle -> eğit -> kalanı model doldursun.

NEDEN
-----
Araç zaten "model yükle" ve "toplu tahmin" yapabiliyordu, ama bu ikisini
kullanıcı elle sırayla çalıştırmak zorundaydı ve aralarındaki kararları
kendisi vermek durumundaydı: yeterli etiket var mı, hangi resimler kaldı,
hangi tahminlere güvenilir. Asıl zamanı kısaltan şey tek tek özellikler değil,
bu kararların otomatikleşmesi.

Döngü:
    1. Yeterlilik denetimi - eğitime değecek kadar etiket var mı?
    2. Eğitim           - mevcut etiketlerle (ayrı ortamda alt süreç)
    3. Toplu tahmin     - sadece etiketlenmemiş resimlere
    4. Ayıklama         - düşük güvenli tahminler inceleme kuyruğuna
    5. Gerekirse 2'ye dön (kullanıcı düzelttikten sonra)

Bu modül KARAR verir, iş yapmaz: Qt bilmez, alt süreç başlatmaz, dosya
yazmaz (okur). Böylece bütün eşikler ve sayımlar test edilebilir. Arayüz
tarafı bu kararları alıp QProcess ile uygular.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

from . import yolo_io

# --------------------------------------------------------------- eşikler
#
# Bu sayılar deneyden değil, "model öğrenemezse kullanıcı zamanı boşa gider"
# ilkesinden geliyor. Azıyla eğitim teknik olarak çalışır ama çıkan model
# rastgeleye yakın tahmin üretir; kullanıcı bunu düzeltmek için elle
# etiketlemekten daha çok zaman harcar. Bu yüzden ALT SINIR koyuyoruz ve
# sebebini kullanıcıya yazıyoruz.

MIN_IMAGES = 10               # eğitime girecek en az etiketli resim
MIN_PER_CLASS = 5             # her sınıf için en az örnek
RECOMMENDED_IMAGES = 50       # bunun altında uyarı verilir ama engellenmez
RECOMMENDED_PER_CLASS = 20

# Tahmin güveni bunun altındaysa kutu yine de yazılır ama resim incelemeye
# düşer. Üstündeyse kabul edilmiş sayılır.
REVIEW_BELOW = 0.50
# Bunun da altındaki tahminler hiç yazılmaz: gürültü, temizlemesi uzun sürer.
DISCARD_BELOW = 0.20


class Readiness:
    """Eğitime hazır mıyız - ve değilsek NEDEN değiliz."""

    def __init__(self, labeled: int, per_class: Dict[int, int],
                 class_names: Sequence[str], unlabeled: int):
        self.labeled = labeled
        self.per_class = dict(per_class)
        self.class_names = list(class_names)
        self.unlabeled = unlabeled

    # --- engeller (eğitim başlatılamaz) ---
    @property
    def blocking_reasons(self) -> List[str]:
        sebepler: List[str] = []
        if not self.class_names:
            sebepler.append("Hiç sınıf tanımlanmamış.")
        if self.labeled < MIN_IMAGES:
            sebepler.append(
                f"Etiketli resim sayısı {self.labeled}; en az {MIN_IMAGES} gerekiyor. "
                "Daha azıyla çıkan model rastgeleye yakın tahmin üretir ve "
                "düzeltmesi elle etiketlemekten uzun sürer.")
        eksik = [self.name_of(cid) for cid in range(len(self.class_names))
                 if self.per_class.get(cid, 0) < MIN_PER_CLASS]
        if eksik:
            sebepler.append(
                "Şu sınıflarda en az " + str(MIN_PER_CLASS) + " örnek yok: "
                + ", ".join(eksik)
                + ". Örneği olmayan sınıfı model hiç öğrenemez.")
        return sebepler

    # --- uyarılar (eğitim başlar, ama beklenti düşük tutulmalı) ---
    @property
    def warnings(self) -> List[str]:
        uyarilar: List[str] = []
        if MIN_IMAGES <= self.labeled < RECOMMENDED_IMAGES:
            uyarilar.append(
                f"{self.labeled} etiketli resim az sayılır; {RECOMMENDED_IMAGES} "
                "civarında daha isabetli sonuç alınır. İlk turda tahminlerin "
                "çoğunu düzeltmeniz normaldir.")
        zayif = [self.name_of(cid) for cid in range(len(self.class_names))
                 if MIN_PER_CLASS <= self.per_class.get(cid, 0) < RECOMMENDED_PER_CLASS]
        if zayif:
            uyarilar.append("Az örnekli sınıflar: " + ", ".join(zayif))
        if self.class_names and self.per_class:
            degerler = [self.per_class.get(i, 0) for i in range(len(self.class_names))]
            if degerler and max(degerler) >= 10 * max(1, min(degerler)):
                uyarilar.append(
                    "Sınıflar arası örnek sayısı çok dengesiz; az örnekli "
                    "sınıflar bastırılabilir.")
        return uyarilar

    @property
    def ready(self) -> bool:
        return not self.blocking_reasons

    def name_of(self, class_id: int) -> str:
        if 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"sınıf {class_id}"

    def summary(self) -> str:
        satirlar = [f"Etiketli resim: {self.labeled}",
                    f"Etiketsiz resim: {self.unlabeled}"]
        for cid in range(len(self.class_names)):
            satirlar.append(f"  {self.name_of(cid)}: "
                            f"{self.per_class.get(cid, 0)} kutu")
        return "\n".join(satirlar)


def assess(image_paths: Sequence[str], label_dir: str,
           class_names: Sequence[str]) -> Readiness:
    """
    Klasörü tarar ve eğitime hazırlık durumunu çıkarır.

    'Etiketli' = içinde en az bir kutu olan .txt. Boş .txt bilinçli olarak
    etiketsiz SAYILMAZ ama arka plan örneği olarak eğitime girer; ikisini
    karıştırmak sayımları yanıltır.
    """
    etiketli = 0
    etiketsiz = 0
    sinif_basi: Dict[int, int] = {}
    for resim in image_paths:
        etiket = yolo_io.label_path_for(resim, label_dir)
        if not os.path.isfile(etiket):
            etiketsiz += 1
            continue
        satirlar = yolo_io.load_raw(etiket)
        if not satirlar:
            continue                      # boş .txt = incelenmiş arka plan
        etiketli += 1
        for satir in satirlar:
            sinif_basi[satir[0]] = sinif_basi.get(satir[0], 0) + 1
    return Readiness(etiketli, sinif_basi, class_names, etiketsiz)


# --------------------------------------------------------------- hedefleme
def pending_images(image_paths: Sequence[str], label_dir: str) -> List[str]:
    """
    Modelin dolduracağı resimler: .txt dosyası HİÇ olmayanlar.

    Boş .txt'si olanlar dışarıda bırakılır: kullanıcı o resme bakıp "nesne
    yok" demiştir, modelin oraya kutu atması bu kararı bozar.
    """
    bekleyen: List[str] = []
    for resim in image_paths:
        etiket = yolo_io.label_path_for(resim, label_dir)
        if not os.path.isfile(etiket):
            bekleyen.append(resim)
    return bekleyen


def filter_predictions(predictions: Sequence[Tuple[int, float, float, float,
                                                   float, float]],
                       review_below: float = REVIEW_BELOW,
                       discard_below: float = DISCARD_BELOW
                       ) -> Tuple[List[Tuple[int, float, float, float, float]],
                                  bool]:
    """
    Tahminleri ayıklar.

    Girdi satırı: (sınıf, güven, xc, yc, w, h)
    Dönüş: (yazılacak kutular, incelemeye_düşsün_mü)

    İki eşik var çünkü tek eşik iki farklı sorunu birden çözemiyor:
      - `discard_below` altındakiler gürültüdür, yazmak zarar;
      - arada kalanlar işe yarar ama güvenilmez, bu yüzden yazılır AMA resim
        inceleme kuyruğuna girer, böylece kullanıcı mutlaka üstünden geçer.
    """
    kutular: List[Tuple[int, float, float, float, float]] = []
    incele = False
    for sinif, guven, xc, yc, w, h in predictions:
        if guven < discard_below:
            continue
        if guven < review_below:
            incele = True
        kutular.append((sinif, xc, yc, w, h))
    if not kutular:
        incele = True              # model hiçbir şey bulamadı: insan baksın
    return kutular, incele


def next_action(readiness: Readiness, has_model: bool,
                pending: int) -> Tuple[str, str]:
    """
    Döngünün bir sonraki adımı ve kullanıcıya gösterilecek cümle.

    Dönüş: (eylem, açıklama)
      'etiketle' - önce elle etiket gerekiyor
      'egit'     - eğitime hazır, model yok ya da yenilenmeli
      'tahmin'   - model var, doldurulacak resim var
      'bitti'    - yapacak iş yok
    """
    if not readiness.ready:
        return "etiketle", " ".join(readiness.blocking_reasons)
    if not has_model:
        return "egit", (f"{readiness.labeled} etiketli resimle model eğitilecek, "
                        f"ardından kalan {pending} resim otomatik doldurulacak.")
    if pending:
        return "tahmin", (f"Model hazır. {pending} etiketsiz resim tahminle "
                          "doldurulacak; düşük güvenli olanlar inceleme "
                          "kuyruğuna alınacak.")
    return "bitti", ("Bütün resimler etiketli. Daha isabetli bir model için "
                     "düzeltmelerden sonra yeniden eğitebilirsiniz.")


def cycle_plan(image_paths: Sequence[str], label_dir: str,
               class_names: Sequence[str], has_model: bool = False
               ) -> Dict[str, object]:
    """Tek çağrıda bütün tablo: arayüzün göstereceği özetin kaynağı."""
    durum = assess(image_paths, label_dir, class_names)
    bekleyen = pending_images(image_paths, label_dir)
    eylem, aciklama = next_action(durum, has_model, len(bekleyen))
    return {
        "readiness": durum,
        "pending": bekleyen,
        "action": eylem,
        "message": aciklama,
        "blocking": durum.blocking_reasons,
        "warnings": durum.warnings,
    }
