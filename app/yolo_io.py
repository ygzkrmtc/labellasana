"""
YOLOv8 etiket dosyası okuma/yazma katmanı (Qt bağımsız, birim testi yapılabilir).

Format:
    <class_id> <x_center> <y_center> <width> <height>
Tüm koordinatlar resim genişliğine/yüksekliğine bölünerek 0-1 aralığına
normalize edilir. Satır başına bir kutu, ondalık ayırıcı nokta.
"""

import math
import os
import re
import tempfile
from typing import Iterable, List, Optional, Sequence, Tuple

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jfif")

# (class_id, x1, y1, x2, y2) piksel uzayında
PixelBox = Tuple[int, float, float, float, float]


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


# ---------------------------------------------------------------- matematik
def to_yolo(x1: float, y1: float, x2: float, y2: float,
            img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    """Piksel köşe koordinatlarını normalize merkez/boyut formatına çevirir."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError("Geçersiz resim boyutu.")
    left, right = (x1, x2) if x1 <= x2 else (x2, x1)
    top, bottom = (y1, y2) if y1 <= y2 else (y2, y1)

    # Kutu resmin dışına taşmışsa kırp
    left = max(0.0, min(float(img_w), left))
    right = max(0.0, min(float(img_w), right))
    top = max(0.0, min(float(img_h), top))
    bottom = max(0.0, min(float(img_h), bottom))

    xc = ((left + right) / 2.0) / img_w
    yc = ((top + bottom) / 2.0) / img_h
    w = (right - left) / img_w
    h = (bottom - top) / img_h
    return _clamp01(xc), _clamp01(yc), _clamp01(w), _clamp01(h)


def from_yolo(xc: float, yc: float, w: float, h: float,
              img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    """Normalize YOLO değerlerini piksel köşe koordinatlarına geri çevirir."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError("Geçersiz resim boyutu.")
    cx, cy = xc * img_w, yc * img_h
    bw, bh = w * img_w, h * img_h
    x1 = max(0.0, cx - bw / 2.0)
    y1 = max(0.0, cy - bh / 2.0)
    x2 = min(float(img_w), cx + bw / 2.0)
    y2 = min(float(img_h), cy + bh / 2.0)
    return x1, y1, x2, y2


# ---------------------------------------------------------------- yol yardımcıları
def is_image_file(path: str) -> bool:
    return path.lower().endswith(IMAGE_EXTS)


def label_path_for(image_path: str, label_dir: str) -> str:
    """resim.jpg -> <label_dir>/resim.txt"""
    base = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(label_dir, base + ".txt")


def find_existing_label(image_path: str, label_dir: str) -> Optional[str]:
    """
    Önce ayrılmış etiket klasörüne, bulunamazsa resmin yanına bakar.
    (labelImg ile üretilmiş eski veri setleriyle uyum için.)
    """
    primary = label_path_for(image_path, label_dir)
    if os.path.isfile(primary):
        return primary
    sibling = os.path.splitext(image_path)[0] + ".txt"
    if os.path.isfile(sibling):
        return sibling
    return None


def has_labels(image_path: str, label_dir: str) -> bool:
    p = find_existing_label(image_path, label_dir)
    if not p:
        return False
    try:
        return os.path.getsize(p) > 0
    except OSError:
        return False


def list_images(folder: str) -> List[str]:
    try:
        entries = os.listdir(folder)
    except OSError:
        return []
    files = [os.path.join(folder, f) for f in entries if is_image_file(f)]
    files = [f for f in files if os.path.isfile(f)]
    files.sort(key=lambda p: os.path.basename(p).lower())
    return files


# ---------------------------------------------------------------- etiket G/Ç
def save_labels(txt_path: str, boxes: Sequence[PixelBox],
                img_w: int, img_h: int, decimals: int = 6) -> None:
    """
    Kutuları YOLO formatında yazar. Kutu yoksa boş dosya yazılır; bu, resmin
    'arka plan örneği olarak gözden geçirildiği' anlamına gelir (YOLO standardı).
    """
    lines = []
    for class_id, x1, y1, x2, y2 in boxes:
        xc, yc, w, h = to_yolo(x1, y1, x2, y2, img_w, img_h)
        if w <= 0 or h <= 0:
            continue  # dejenere kutuyu yazma
        lines.append(f"{int(class_id)} {xc:.{decimals}f} {yc:.{decimals}f} "
                     f"{w:.{decimals}f} {h:.{decimals}f}")
    # Atomik yazım: yazma yarıda kalırsa eski etiketler yerinde kalır.
    _atomic_write(txt_path, ("\n".join(lines) + "\n") if lines else "")


def load_raw(txt_path: str) -> List[Tuple[int, float, float, float, float]]:
    """
    YOLO dosyasını normalize haliyle okur: (class_id, xc, yc, w, h).
    Bozuk satırlar sessizce atlanır, dosyanın tamamı çöpe gitmez.
    """
    rows: List[Tuple[int, float, float, float, float]] = []
    if not txt_path or not os.path.isfile(txt_path):
        return rows
    try:
        with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
    except OSError:
        return rows

    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", ".").split()
        # TAM 5 alan: <sınıf> xc yc w h. Daha fazlası poligon (segment) satırıdır
        # ve ilk dört sayısı kutu DEĞİLDİR — onu kutu diye okumak tuvale gerçekte
        # olmayan bir dikdörtgen çizer, sonraki kayıtta da diske yazar. Karışık
        # klasör (kutu + maske) artık olağan olduğu için bu ayrım şart.
        if len(parts) != 5:
            continue
        try:
            cid = int(float(parts[0]))
            xc, yc, w, h = (float(parts[1]), float(parts[2]),
                            float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        if cid < 0 or w <= 0 or h <= 0:
            continue
        # NaN her karşılaştırmada False döndürür, dolayısıyla üstteki guard onu
        # geçirir. Geçerse de bir kayıt turundan sonra tam ekran kutuya dönüşür
        # (max(0, nan) -> 0, min(w, nan) -> w). Bu yüzden ayrıca eleniyor.
        if not all(math.isfinite(v) for v in (xc, yc, w, h)):
            continue
        rows.append((cid, xc, yc, w, h))
    return rows


def load_labels(txt_path: str, img_w: int, img_h: int) -> List[PixelBox]:
    """YOLO dosyasını okuyup piksel koordinatlarına çevirir."""
    result: List[PixelBox] = []
    for cid, xc, yc, w, h in load_raw(txt_path):
        x1, y1, x2, y2 = from_yolo(xc, yc, w, h, img_w, img_h)
        if x2 - x1 < 1e-6 or y2 - y1 < 1e-6:
            continue
        result.append((cid, x1, y1, x2, y2))
    return result


# ---------------------------------------------------------------- yedekleme
BACKUP_DIRNAME = ".backup"

# Yedek adı: <stem>.<YYYYAAGG-SSDDSS-mmm>.txt
#
# Eşleşme neden desenle yapılıyor: eskiden "stem ile başlıyor mu" diye
# bakılıyordu. 'scan.jpg' ile 'scan.2.jpg' bir arada olduğunda
# 'scan.2.<damga>.txt' dosyası 'scan.' ile de başladığı için ikisinin
# yedekleri birbirine karışıyordu — rotasyon yanlış dosyayı siliyor, "yedekten
# geri yükle" başka resmin kutularını açıyordu. Desen, damganın kendisini
# zorunlu kıldığı için 'scan.2....' artık 'scan' ile eşleşmez.
# Damga: YYYYAAGG-SSDDSS, isteğe bağlı milisaniye ve çakışma eki (-NNN -NNN).
_STAMP = r"\d{8}-\d{6}(?:-\d{3}){0,2}"


def _backup_pattern(stem: str):
    return re.compile(r"^" + re.escape(stem) + r"\." + _STAMP + r"\.txt$")


def _backup_stamp() -> str:
    """Milisaniyeli zaman damgası: aynı saniyede art arda kayıtlar ezilmesin."""
    import time
    now = time.time()
    return (time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
            + f"-{int((now % 1) * 1000):03d}")


def backup_label(txt_path: str, keep: int = 5) -> Optional[str]:
    """
    Üzerine yazmadan önce mevcut etiket dosyasının kopyasını
    <klasör>/.backup/ altına zaman damgasıyla alır. Dosya başına son `keep`
    sürüm tutulur. Kayıt akışını bloklamaması için hatalar yutulur.
    """
    import shutil
    if not txt_path or not os.path.isfile(txt_path):
        return None
    folder = os.path.dirname(os.path.abspath(txt_path))
    stem = os.path.splitext(os.path.basename(txt_path))[0]
    backup_dir = os.path.join(folder, BACKUP_DIRNAME)
    try:
        os.makedirs(backup_dir, exist_ok=True)
        target = os.path.join(backup_dir, f"{stem}.{_backup_stamp()}.txt")
        # Aynı milisaniyede ikinci bir kayıt gelirse üzerine yazmak yerine
        # yeni bir ad üret: 'son 5 sürüm' sözü ancak böyle tutulur.
        suffix = 0
        while os.path.exists(target) and suffix < 1000:
            suffix += 1
            target = os.path.join(backup_dir,
                                  f"{stem}.{_backup_stamp()}-{suffix:03d}.txt")
        shutil.copy2(txt_path, target)
    except OSError:
        return None

    try:
        pattern = _backup_pattern(stem)
        existing = sorted(f for f in os.listdir(backup_dir) if pattern.match(f))
        for old in existing[:-keep]:
            try:
                os.remove(os.path.join(backup_dir, old))
            except OSError:
                pass
    except OSError:
        pass
    return target


def list_backups(txt_path: str) -> List[str]:
    """Bir etiket dosyasının yedeklerini yeniden eskiye doğru listeler."""
    if not txt_path:
        return []
    folder = os.path.dirname(os.path.abspath(txt_path))
    stem = os.path.splitext(os.path.basename(txt_path))[0]
    backup_dir = os.path.join(folder, BACKUP_DIRNAME)
    if not os.path.isdir(backup_dir):
        return []
    try:
        pattern = _backup_pattern(stem)
        names = [f for f in os.listdir(backup_dir) if pattern.match(f)]
    except OSError:
        return []
    names.sort(reverse=True)
    return [os.path.join(backup_dir, n) for n in names]


def backup_files(label_dir: str) -> List[str]:
    """Klasördeki tüm yedek dosyaları (sınıf numaraları toplu değişince gerekir)."""
    backup_dir = os.path.join(label_dir, BACKUP_DIRNAME)
    if not os.path.isdir(backup_dir):
        return []
    pattern = re.compile(r"^.+\." + _STAMP + r"\.txt$")
    try:
        return [os.path.join(backup_dir, f)
                for f in sorted(os.listdir(backup_dir)) if pattern.match(f)]
    except OSError:
        return []


# ---------------------------------------------------------------- classes.txt
def _atomic_write(path: str, text: str) -> None:
    """
    Önce geçici dosyaya yaz, sonra yerine taşı.

    Doğrudan üzerine yazmak, yazma ortasında bir hata olursa (disk doluysa,
    program kapanırsa) eski iyi dosyayı yarım bir dosyayla değiştirir —
    proje dosyası ve onay kuyruğu böyle tamamen kaybolabiliyordu.
    os.replace aynı dosya sisteminde atomiktir: ya eski içerik ya yeni.
    """
    folder = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(folder, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=folder,
        prefix=".tmp-", suffix=".swap", delete=False)
    try:
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, path)
    except BaseException:
        try:
            os.remove(handle.name)
        except OSError:
            pass
        raise


def save_classes(path: str, names: Iterable[str]) -> None:
    _atomic_write(path, "".join(f"{n}\n" for n in names))


def load_classes(path: str) -> List[str]:
    """
    classes.txt'i SATIR SIRASINI KORUYARAK okur.

    Boş satırlar atılamaz: sınıf kimliği satır numarasıdır, dolayısıyla
    araya düşmüş tek bir boş satır kendisinden sonraki her kimliği bir
    kaydırır ve diskteki bütün etiketler yanlış sınıfı gösterir. Sondaki boş
    satırlar ise gerçek bir sınıf değildir; onlar kırpılır.
    """
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = [ln.strip() for ln in f.read().splitlines()]
    except OSError:
        return []
    while lines and not lines[-1]:
        lines.pop()
    return lines


def label_files(label_dir: str) -> List[str]:
    """Klasördeki gerçek etiket dosyaları (classes.txt bir etiket dosyası DEĞİLDİR)."""
    if not label_dir or not os.path.isdir(label_dir):
        return []
    found = []
    for filename in sorted(os.listdir(label_dir)):
        if not filename.lower().endswith(".txt") or filename.lower() == "classes.txt":
            continue
        path = os.path.join(label_dir, filename)
        if os.path.isfile(path):
            found.append(path)
    return found


def count_class_usage(label_dir: str, class_id: int) -> Tuple[int, int]:
    """
    Bir sınıfın veri setindeki ağırlığı: (dosya sayısı, kutu sayısı).

    Toplu değişiklikten ÖNCE kullanıcıya "kaç dosyaya dokunulacak" demek için;
    geri alınamayan bir işlemi körlemesine onaylatmamak adına.
    """
    files = boxes = 0
    for path in label_files(label_dir):
        here = sum(1 for row in load_raw(path) if row[0] == class_id)
        if here:
            files += 1
            boxes += here
    return files, boxes


def _rewrite_class_ids(path: str, convert, backup: bool = False) -> bool:
    """
    Bir etiket dosyasındaki sınıf kimliklerini `convert` ile yeniden yazar.

    convert(cid) -> yeni kimlik, ya da None (satır silinir).
    Koordinatlar, satır sırası ve tanımadığımız ek sütunlar olduğu gibi kalır:
    bu fonksiyon yalnızca ilk alana dokunur. Dönüş: dosya değişti mi.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return False

    out, touched = [], False
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            out.append(line)
            continue
        try:
            cid = int(float(parts[0]))
        except ValueError:
            out.append(line)
            continue
        new_id = convert(cid)
        if new_id is None:
            touched = True
            continue
        if new_id != cid:
            touched = True
            parts[0] = str(new_id)
        out.append(" ".join(parts))

    if not touched:
        return False
    if backup:
        backup_label(path)
    try:
        _atomic_write(path, "\n".join(out) + ("\n" if out else ""))
        return True
    except OSError:
        return False


def _rewrite_all(label_dir: str, convert, include_backups: bool,
                 backup: bool = False) -> int:
    """
    İki ayrı "yedek" kavramı vardır, karıştırılmamalı:

    backup=True         : DEĞİŞTİRMEDEN ÖNCE her dosyanın yedeğini al.
                          Toplu bir sınıf değişikliğinden geri dönebilmek için.
    include_backups=True: .backup/ içindeki dosyaları DA yeniden numaralandır.
                          Aksi hâlde eski bir yedeği geri yüklemek, artık başka
                          bir sınıfı gösteren kimlikleri geri getirir.

    İkisi birlikte kullanılır: önce taze yedek alınır, sonra hem güncel
    dosyalar hem de eski yedekler aynı eşlemeden geçirilir.
    """
    changed = sum(1 for path in label_files(label_dir)
                  if _rewrite_class_ids(path, convert, backup=backup))
    if include_backups:
        # Yedeklerin yedeğini almak anlamsız: backup=False
        changed += sum(1 for path in backup_files(label_dir)
                       if _rewrite_class_ids(path, convert))
    return changed


def reassign_label_files(label_dir: str, old_id: int, new_id: int,
                         include_backups: bool = True,
                         backup: bool = False) -> int:
    """
    Diskteki tüm etiket dosyalarında bir sınıfın kutularını başka sınıfa taşır.

    Sınıf silinirken 'kutuları başka sınıfa taşı' seçeneği ve "tüm veri
    setinde değiştir" kapsamı bunu kullanır. İkincisinde backup=True
    verilir: işlem Ctrl+Z ile geri alınamadığı için tek dönüş yolu yedektir.

    Dönüş: değiştirilen dosya sayısı (yedekler hariç).
    """
    if not os.path.isdir(label_dir) or old_id == new_id:
        return 0
    live = sum(1 for path in label_files(label_dir)
               if _rewrite_class_ids(
                   path, lambda cid: new_id if cid == old_id else cid,
                   backup=backup))
    if include_backups:
        for path in backup_files(label_dir):
            _rewrite_class_ids(path,
                               lambda cid: new_id if cid == old_id else cid)
    return live


def remap_label_files(label_dir: str, mapping,
                      include_backups: bool = True) -> int:
    """
    Bir sınıf silindiğinde diskteki tüm .txt dosyalarındaki id'leri düzeltir.
    mapping: {eski_id: yeni_id veya None}. None olan satırlar silinir.
    Dönüş: güncellenen dosya sayısı.
    """
    if not os.path.isdir(label_dir):
        return 0
    return _rewrite_all(label_dir,
                        lambda cid: mapping.get(cid, cid),
                        include_backups)
