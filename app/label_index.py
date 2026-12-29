"""
Resim -> içerdiği sınıflar indeksi (Qt bağımsız, birim testi yapılabilir).

Neden var: "hangi resimlerde 'aku' var?" sorusu, resim listesinde her satır
için cevaplanmak zorunda. Bu soruyu her seferinde diske sorarsak 5000 resimlik
bir klasörde her tıklama 5000 dosya okuması demek olur ve arayüz takılır.

Bu yüzden cevap bir kez hesaplanıp bellekte tutulur:

    klasör açılışı  -> build()           (tek tam tarama)
    kayıt           -> set_for()         (tek resim, diske hiç gidilmez)
    sınıf silme     -> apply_mapping()
    toplu değişim   -> build()           (nadir; yine tek tarama)

Ölçüm (5000 etiket dosyası, Linux, sıcak önbellek): listenin zaten her
tazelemede yaptığı `stat` çağrıları ~14 ms, bu indeksin kurulumu ~46 ms.
Üç katı, ama yalnızca klasör açılırken bir kez ödeniyor; sorgular bellekten.

Anahtar olarak dosya adı kullanılır; uygulamanın geri kalanı da resimleri
bu şekilde adlandırır.
"""

import os
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence

from . import yolo_io


class LabelIndex:
    """Resim adı -> o resimde geçen sınıf kimlikleri."""

    def __init__(self):
        self._by_image: Dict[str, FrozenSet[int]] = {}

    # ------------------------------------------------------------ kurma
    def build(self, image_paths: Sequence[str], label_dir: str) -> None:
        """Tüm klasörü tek geçişte tarar. Önceki içerik atılır."""
        self._by_image = {}
        has_dir = bool(label_dir) and os.path.isdir(label_dir)
        for path in image_paths:
            if not has_dir:
                self._by_image[os.path.basename(path)] = frozenset()
                continue
            txt = yolo_io.find_existing_label(path, label_dir)
            self._by_image[os.path.basename(path)] = (
                self._read_ids(txt) if txt else frozenset())

    @staticmethod
    def _read_ids(txt_path: str) -> FrozenSet[int]:
        return frozenset(row[0] for row in yolo_io.load_raw(txt_path))

    # ------------------------------------------------------------ güncelleme
    def set_for(self, image_path: str, class_ids: Iterable[int]) -> None:
        """Tek bir resmin sınıflarını günceller (kaydetme sonrası)."""
        self._by_image[os.path.basename(image_path)] = frozenset(
            int(value) for value in class_ids)

    def refresh_from_disk(self, image_path: str, label_dir: str) -> None:
        """Tek bir resmi diskten tazeler."""
        txt = (yolo_io.find_existing_label(image_path, label_dir)
               if label_dir else None)
        self._by_image[os.path.basename(image_path)] = (
            self._read_ids(txt) if txt else frozenset())

    def apply_mapping(self, mapping: Dict[int, Optional[int]]) -> None:
        """
        Sınıf silindiğinde kimlikleri yeniden numaralandırır.

        Diskteki `.txt` dosyalarına uygulanan eşlemenin aynısı indekse de
        uygulanmalı; yoksa indeks ile disk ayrışır ve liste yanlış renk
        gösterir — kullanıcıya söylenen sessiz bir yalan olur.
        """
        updated = {}
        for name, ids in self._by_image.items():
            new_ids = set()
            for class_id in ids:
                target = mapping.get(class_id, class_id)
                if target is not None:
                    new_ids.add(target)
            updated[name] = frozenset(new_ids)
        self._by_image = updated

    def rename_class(self, old_id: int, new_id: int) -> None:
        """Bir sınıfın kutuları başka sınıfa taşındığında."""
        if old_id == new_id:
            return
        self.apply_mapping({old_id: new_id})

    def clear(self) -> None:
        self._by_image = {}

    # ------------------------------------------------------------ sorgular
    def classes_for(self, image_path: str) -> FrozenSet[int]:
        return self._by_image.get(os.path.basename(image_path), frozenset())

    def contains(self, image_path: str, class_id: int) -> bool:
        return class_id in self.classes_for(image_path)

    def images_with(self, class_id: int, image_paths: Sequence[str]) -> List[str]:
        return [path for path in image_paths if self.contains(path, class_id)]

    def count_with(self, class_id: int) -> int:
        return sum(1 for ids in self._by_image.values() if class_id in ids)

    def __len__(self) -> int:
        return len(self._by_image)
