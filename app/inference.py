"""
ONNX üzerinden YOLOv8 çıkarımı (model destekli ön-etiketleme).

Neden ONNX? `ultralytics` + `torch` ikilisi paketlenmiş uygulamaya ~2 GB ekler.
`onnxruntime` ~50 MB'dır ve tek başına yeterlidir. Kullanıcı modelini
`yolo export model=best.pt format=onnx` ile bir kez dışa aktarır.

Bu modül Qt bilmez; girdi (H, W, 3) uint8 RGB numpy dizisidir.
"""

import ast
import os
from typing import List, Optional, Sequence, Tuple

# İçe aktarma hataları YUTULMAZ, kaydedilir: onnxruntime Windows'ta eksik
# Visual C++ çalışma zamanı yüzünden ImportError dışında hatalar da verebilir.
# Gerçek hata metni olmadan kullanıcı "kurulu ama çalışmıyor" ile baş başa kalır.
IMPORT_ERRORS = {}

try:
    import numpy as np
    HAS_NUMPY = True
except Exception as _exc:                              # pragma: no cover
    np = None
    HAS_NUMPY = False
    IMPORT_ERRORS["numpy"] = f"{type(_exc).__name__}: {_exc}"

try:
    import onnxruntime as ort
    HAS_ORT = True
except Exception as _exc:                              # pragma: no cover
    ort = None
    HAS_ORT = False
    IMPORT_ERRORS["onnxruntime"] = f"{type(_exc).__name__}: {_exc}"

try:
    import cv2 as _cv2
    _HAS_CV2 = True
except Exception:                                      # pragma: no cover
    _cv2 = None
    _HAS_CV2 = False

# (class_id, x1, y1, x2, y2, score) — orijinal resim pikselinde
Detection = Tuple[int, float, float, float, float, float]


def available() -> bool:
    return HAS_ORT and HAS_NUMPY


def unavailable_reason() -> str:
    if not HAS_NUMPY:
        return IMPORT_ERRORS.get("numpy", "numpy kurulu değil (pip install numpy)")
    if not HAS_ORT:
        return IMPORT_ERRORS.get("onnxruntime",
                                 "onnxruntime kurulu değil (pip install onnxruntime)")
    return ""


def missing_packages() -> List[str]:
    missing = []
    if not HAS_NUMPY:
        missing.append("numpy")
    if not HAS_ORT:
        missing.append("onnxruntime")
    return missing


# ------------------------------------------------------------------ ön işleme
def letterbox(image, size=640, color: int = 114):
    """
    Resmi en-boy oranını bozmadan hedef tuvale oturtur.

    `size` bir tamsayı (kare tuval) ya da (yükseklik, genişlik) olabilir:
    `yolo export imgsz=[480,640]` ile üretilmiş dikdörtgen girişli modeller
    kare varsayımıyla her çağrıda hata veriyordu.

    Dönüş: (tuval, oran, pad_x, pad_y). Kutuları geri çevirmek için bu üç
    değer gerekir — burada yapılan hata, kutuların resmin yanlış yerine
    düşmesi olarak görünür, bu yüzden ayrı bir fonksiyon ve ayrı testi var.
    """
    if isinstance(size, (tuple, list)):
        target_h, target_w = int(size[0]), int(size[1])
    else:
        target_h = target_w = int(size)
    if target_h <= 0 or target_w <= 0:
        raise ValueError("Geçersiz hedef boyut")

    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Geçersiz resim boyutu")
    ratio = min(target_w / width, target_h / height)
    new_w = max(1, int(round(width * ratio)))
    new_h = max(1, int(round(height * ratio)))
    pad_x = (target_w - new_w) / 2.0
    pad_y = (target_h - new_h) / 2.0

    if _HAS_CV2:
        resized = _cv2.resize(image, (new_w, new_h), interpolation=_cv2.INTER_LINEAR)
    else:
        ys = (np.arange(new_h) / ratio).astype(np.int32).clip(0, height - 1)
        xs = (np.arange(new_w) / ratio).astype(np.int32).clip(0, width - 1)
        resized = image[ys][:, xs]

    canvas = np.full((target_h, target_w, image.shape[2]), color, dtype=np.uint8)
    top, left = int(round(pad_y)), int(round(pad_x))
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas, ratio, float(left), float(top)


# ------------------------------------------------------------------ NMS
def nms(boxes, scores, iou_threshold: float = 0.45) -> List[int]:
    """Örtüşen kutuları eleyip tutulacakların indekslerini döndürür."""
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[current] + areas[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        order = rest[iou <= iou_threshold]
    return keep


def class_aware_nms(boxes, scores, class_ids, iou_threshold: float = 0.45) -> List[int]:
    """Sınıflar birbirini bastırmasın diye kutuları sınıfa göre kaydırıp NMS uygular."""
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    class_ids = np.asarray(class_ids)
    # Kaydırma miktarı koordinatların TÜM aralığını aşmalı. Yalnızca en büyük
    # değere bakmak, negatif koordinat varken (NMS kırpmadan önce çalışınca
    # olur) yetersiz bir kaydırma üretir ve farklı sınıflar yine birbirini
    # bastırır.
    if boxes.size:
        span = float(np.max(boxes) - np.min(boxes)) + 1.0
    else:
        span = 1.0
    offset = class_ids.astype(np.float32)[:, None] * span
    return nms(boxes + offset, scores, iou_threshold)


# ------------------------------------------------------------------ çözümleme
def decode_output(output, conf_threshold: float = 0.25,
                  num_classes: Optional[int] = None):
    """
    Ham model çıktısını (kutular, skorlar, sınıflar) üçlüsüne çevirir.

    YOLOv8 çıktısı (1, 4+nc, N) biçimindedir; bazı dışa aktarımlar (1, N, 4+nc)
    verir. Objectness sütunu taşıyan YOLOv5 biçimi (5+nc) de desteklenir.
    Kutular letterbox uzayında xyxy olarak döner.
    """
    array = np.asarray(output)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"Beklenmeyen çıktı boyutu: {np.asarray(output).shape}")

    rows, cols = array.shape
    # Hangi eksen öznitelik ekseni? Sınıf sayısı biliniyorsa kesin karar verilir,
    # bilinmiyorsa "öznitelik sayısı çapa sayısından küçüktür" varsayımı kullanılır.
    transpose = None
    if num_classes is not None:
        candidates = (num_classes + 4, num_classes + 5)
        if rows in candidates and cols not in candidates:
            transpose = True
        elif cols in candidates and rows not in candidates:
            transpose = False
    if transpose is None:
        transpose = rows < cols
    if transpose:
        array = array.T
    predictions = array
    attributes = predictions.shape[1]

    # Objectness sütunu YALNIZCA sınıf sayısı biliniyorsa güvenle tanınır.
    # Bilinmiyorsa v8 varsayılır ve belirsizlik model yüklenirken kullanıcıya
    # bildirilir (bkz. layout_is_ambiguous).
    v5_layout = (num_classes is not None and attributes == num_classes + 5)
    if v5_layout:
        objectness = predictions[:, 4]
        class_scores = predictions[:, 5:] * objectness[:, None]
    else:
        class_scores = predictions[:, 4:]

    if class_scores.shape[1] == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)

    class_ids = class_scores.argmax(axis=1)
    confidences = class_scores.max(axis=1)
    mask = confidences >= conf_threshold
    if not mask.any():
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)

    centers = predictions[mask, :4]
    confidences = confidences[mask]
    class_ids = class_ids[mask].astype(np.int32)

    cx, cy, w, h = centers[:, 0], centers[:, 1], centers[:, 2], centers[:, 3]
    boxes = np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1)
    return boxes.astype(np.float32), confidences.astype(np.float32), class_ids


def layout_is_ambiguous(attributes: int, num_classes: Optional[int]) -> bool:
    """
    Sınıf adları olmadan çıktı düzeni kesin bilinebilir mi?

    Bilinemez. 4. sütun YOLOv5'te objectness, YOLOv8'de 0. sınıfın puanıdır
    ve ikisi de 0..1 aralığındadır; 0. sınıfı baskın bir v8 modeli ile bir v5
    modeli sayısal olarak birbirinin aynısıdır. Bu yüzden TAHMİN YÜRÜTMÜYORUZ:
    v8 varsayılır (bugün yaygın olan dışa aktarım) ve belirsizlik kullanıcıya
    söylenir. Sessizce yanlış skor üretmektense eksik bilgiyi bildirmek daha
    iyidir; ultralytics ile yapılan normal bir dışa aktarım sınıf adlarını
    zaten yazar ve bu durum hiç oluşmaz.
    """
    return num_classes is None and attributes >= 6


def _plausible_scores(scores) -> bool:
    """Güven değerleri 0..1 dışına çıkıyorsa çözümleme düzeni yanlıştır."""
    if scores.size == 0:
        return True
    return bool(float(scores.min()) >= -1e-6 and float(scores.max()) <= 1.0 + 1e-6)


def scale_boxes(boxes, ratio: float, pad_x: float, pad_y: float,
                orig_w: int, orig_h: int, clip: bool = True):
    """Letterbox uzayındaki kutuları orijinal resim pikseline geri çevirir."""
    if len(boxes) == 0:
        return np.zeros((0, 4), np.float32)
    result = np.asarray(boxes, dtype=np.float32).copy()
    result[:, [0, 2]] -= pad_x
    result[:, [1, 3]] -= pad_y
    result /= max(ratio, 1e-9)
    if clip:
        result[:, [0, 2]] = result[:, [0, 2]].clip(0, orig_w)
        result[:, [1, 3]] = result[:, [1, 3]].clip(0, orig_h)
    return result


def postprocess(output, ratio: float, pad_x: float, pad_y: float,
                orig_w: int, orig_h: int, conf_threshold: float = 0.25,
                iou_threshold: float = 0.45,
                num_classes: Optional[int] = None,
                min_size: float = 2.0) -> List[Detection]:
    """Ham çıktıdan, resim pikselinde temizlenmiş tespit listesi üretir."""
    boxes, scores, class_ids = decode_output(output, conf_threshold, num_classes)
    if len(boxes) == 0:
        return []
    if not _plausible_scores(scores):
        # Güven 0..1 dışındaysa çıktı düzeni beklediğimiz gibi değil (örneğin
        # NMS'i modele gömen 'end2end' dışa aktarımı). Uydurma kutu üretmek
        # yerine boş dön: kullanıcı eksik tahmini fark eder, yanlış olanı
        # fark edemez.
        return []

    # ÖNCE NMS, SONRA kırpma. Ters sırada, resmin dışına taşan iki ayrı kutu
    # kırpıldıktan sonra üst üste biniyor ve gerçek bir kenar tespiti
    # bastırılıyordu: 2000x100'lük bir resimde IoU 0.02 olan iki kutu,
    # kırpma sonrası 0.91 oluyordu.
    unclipped = scale_boxes(boxes, ratio, pad_x, pad_y, orig_w, orig_h,
                            clip=False)
    keep = class_aware_nms(unclipped, scores, class_ids, iou_threshold)
    boxes = scale_boxes(boxes, ratio, pad_x, pad_y, orig_w, orig_h, clip=True)

    detections: List[Detection] = []
    for index in keep:
        x1, y1, x2, y2 = boxes[index]
        if (x2 - x1) < min_size or (y2 - y1) < min_size:
            continue
        detections.append((int(class_ids[index]), float(x1), float(y1),
                           float(x2), float(y2), float(scores[index])))
    detections.sort(key=lambda d: d[5], reverse=True)
    return detections


# ------------------------------------------------------------------ model
class OnnxDetector:
    """Yüklenmiş bir ONNX YOLOv8 modelini saran ince katman."""

    def __init__(self, model_path: str, size: Optional[int] = None):
        if not available():
            raise RuntimeError(unavailable_reason())
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)

        self.path = model_path
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name

        # Dikdörtgen girişli modeller de desteklenmeli: yükseklik ve genişlik
        # ayrı okunur. Sadece shape[2] okunup kare varsayıldığında
        # imgsz=[480,640] ile dışa aktarılmış her model her çağrıda
        # "Got invalid dimensions for input" hatası veriyordu.
        shape = list(model_input.shape or [])
        detected_h = detected_w = None
        if len(shape) == 4:
            if isinstance(shape[2], int) and shape[2] > 0:
                detected_h = int(shape[2])
            if isinstance(shape[3], int) and shape[3] > 0:
                detected_w = int(shape[3])

        if size is not None:
            self.input_shape = (int(size), int(size))
        else:
            fallback = detected_h or detected_w or 640
            self.input_shape = (detected_h or fallback, detected_w or fallback)
        # Geriye dönük uyumluluk: tek sayı bekleyen kod `size` okumaya devam eder
        self.size = int(self.input_shape[0])

        self.class_names: List[str] = self._read_class_names()

    def _read_class_names(self) -> List[str]:
        """Ultralytics dışa aktarımı sınıf adlarını model üstverisine yazar."""
        try:
            metadata = self.session.get_modelmeta().custom_metadata_map or {}
        except Exception:                              # pragma: no cover
            return []
        raw = metadata.get("names")
        if not raw:
            return []
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return []
        if isinstance(parsed, dict):
            try:
                return [str(parsed[key]) for key in sorted(parsed, key=int)]
            except (ValueError, TypeError):
                return [str(value) for value in parsed.values()]
        if isinstance(parsed, (list, tuple)):
            return [str(value) for value in parsed]
        return []

    def predict(self, image, conf_threshold: float = 0.25,
                iou_threshold: float = 0.45) -> List[Detection]:
        """(H, W, 3) uint8 RGB dizi -> tespit listesi."""
        height, width = image.shape[:2]
        canvas, ratio, pad_x, pad_y = letterbox(image, self.input_shape)
        blob = canvas.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]
        outputs = self.session.run(None, {self.input_name: blob})
        return postprocess(outputs[0], ratio, pad_x, pad_y, width, height,
                           conf_threshold, iou_threshold,
                           num_classes=len(self.class_names) or None)


class UltralyticsDetector:
    """
    `.pt` ağırlıklarını doğrudan çalıştıran sarmalayıcı.

    Yalnızca ultralytics'in uygulamayla AYNI Python'da kurulu olduğu durumda
    kullanılabilir; paketlenmiş .exe'de asla. Arayüzü OnnxDetector ile birebir
    aynıdır (path / size / class_names / predict), böylece çağıran taraf
    hangisini kullandığını bilmek zorunda kalmaz.
    """

    def __init__(self, model_path: str, size: int = 640):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        if not has_ultralytics():
            raise RuntimeError(
                "Bu Python ortamında 'ultralytics' kurulu değil; .pt dosyaları "
                "doğrudan çalıştırılamaz. Model ONNX'e çevrilmelidir.")
        from ultralytics import YOLO      # ağır içe aktarma: sadece gerekince

        self.path = model_path
        self.size = int(size)
        self.input_shape = (int(size), int(size))
        self._model = YOLO(model_path)
        names = getattr(self._model, "names", None) or {}
        if isinstance(names, dict):
            try:
                self.class_names = [str(names[key])
                                    for key in sorted(names, key=int)]
            except (ValueError, TypeError):
                self.class_names = [str(value) for value in names.values()]
        else:
            self.class_names = [str(value) for value in names]

    def predict(self, image, conf_threshold: float = 0.25,
                iou_threshold: float = 0.45) -> List[Detection]:
        results = self._model.predict(
            image, imgsz=self.size, conf=conf_threshold, iou=iou_threshold,
            verbose=False)
        detections: List[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for row, cls, score in zip(boxes.xyxy.tolist(),
                                       boxes.cls.tolist(),
                                       boxes.conf.tolist()):
                x1, y1, x2, y2 = row
                detections.append((int(cls), float(x1), float(y1),
                                   float(x2), float(y2), float(score)))
        return detections


def has_ultralytics() -> bool:
    """Uygulamanın çalıştığı Python'da ultralytics var mı? (içe aktarmadan)"""
    import importlib.util
    try:
        return importlib.util.find_spec("ultralytics") is not None
    except (ImportError, ValueError):                  # pragma: no cover
        return False


def is_weights_file(path: str) -> bool:
    """PyTorch ağırlığı mı? (.pt / .pth)"""
    return os.path.splitext(path)[1].lower() in (".pt", ".pth")


def is_onnx_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() == ".onnx"


def sibling_onnx(weights_path: str) -> str:
    """Bir .pt dosyasının yanında beklenen .onnx yolu."""
    return os.path.splitext(weights_path)[0] + ".onnx"


def load_detector(model_path: str, size: Optional[int] = None):
    """
    Uzantıya göre doğru sarmalayıcıyı kurar.

    .onnx -> OnnxDetector (her zaman çalışır)
    .pt   -> ultralytics varsa UltralyticsDetector; yoksa yanında hazır bir
             .onnx varsa o; ikisi de yoksa RuntimeError — çağıran taraf
             dönüştürme teklif eder.
    """
    if is_weights_file(model_path):
        if has_ultralytics():
            return UltralyticsDetector(model_path, size or 640)
        converted = sibling_onnx(model_path)
        if os.path.isfile(converted):
            return OnnxDetector(converted, size)
        raise RuntimeError(
            "'.pt' dosyalarını çalıştırmak için 'ultralytics' gerekir. "
            "Model bir kez ONNX'e çevrilirse uygulama onu tek başına "
            "kullanabilir.")
    return OnnxDetector(model_path, size)


def map_model_classes(model_names: Sequence[str],
                      project_names: Sequence[str]) -> dict:
    """
    Model sınıf kimliklerini projedeki sınıf kimliklerine eşler.

    Adlar birebir (büyük/küçük harf duyarsız) tutuyorsa eşleşir; tutmayanlar
    haritada yer almaz ve çağıran taraf kullanıcıya sorar.
    """
    lookup = {name.strip().lower(): index
              for index, name in enumerate(project_names)}
    mapping = {}
    for model_index, name in enumerate(model_names):
        target = lookup.get(str(name).strip().lower())
        if target is not None:
            mapping[model_index] = target
    return mapping
