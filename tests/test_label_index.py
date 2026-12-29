"""
Resim -> sınıf indeksi ve sınıf değiştirme kapsamı testleri (Qt gerektirmez).

İndeksin tek işi, "hangi resimlerde bu sınıf var?" sorusunu diske gitmeden
cevaplamak. Dolayısıyla iki şey kanıtlanmalı:

  1. Cevap doğru (diskteki etiketlerle birebir aynı).
  2. Cevap, etiketler değiştikçe doğru KALIYOR — sınıf silme, taşıma ve
     kaydetme sonrası indeks ile disk ayrışmıyor.

İkincisi daha önemli: yanlış bir indeks, kullanıcıya "bu resimde aku yok"
diyen sessiz bir yalandır.
"""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import yolo_io                       # noqa: E402
from app.label_index import LabelIndex        # noqa: E402


def write_label(path, class_ids):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for cid in class_ids:
            handle.write(f"{cid} 0.5 0.5 0.2 0.2\n")


def ids_in(path):
    return [row[0] for row in yolo_io.load_raw(path)]


class IndexTestCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.labels = os.path.join(self.dir, "labels")
        os.makedirs(self.labels)
        self.images = []
        for name, ids in (("a.png", [0, 0, 1]),
                          ("b.png", [1]),
                          ("c.png", []),          # boş .txt = arka plan örneği
                          ("d.png", None)):       # hiç .txt yok
            path = os.path.join(self.dir, name)
            with open(path, "wb") as handle:
                handle.write(b"x")
            self.images.append(path)
            if ids is not None:
                write_label(os.path.join(self.labels,
                                         os.path.splitext(name)[0] + ".txt"), ids)
        self.index = LabelIndex()
        self.index.build(self.images, self.labels)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.dir, name)


class TestBuild(IndexTestCase):
    def test_classes_match_disk(self):
        self.assertEqual(self.index.classes_for(self.path("a.png")),
                         frozenset({0, 1}))
        self.assertEqual(self.index.classes_for(self.path("b.png")),
                         frozenset({1}))

    def test_empty_and_missing_labels_are_empty_sets(self):
        self.assertEqual(self.index.classes_for(self.path("c.png")), frozenset())
        self.assertEqual(self.index.classes_for(self.path("d.png")), frozenset())

    def test_every_image_is_known(self):
        # Bilinmeyen resim = işaretsiz satır; hepsi indekste olmalı
        self.assertEqual(len(self.index), len(self.images))

    def test_contains_and_counts(self):
        self.assertTrue(self.index.contains(self.path("a.png"), 0))
        self.assertFalse(self.index.contains(self.path("b.png"), 0))
        self.assertEqual(self.index.count_with(0), 1)
        self.assertEqual(self.index.count_with(1), 2)
        self.assertEqual(self.index.count_with(9), 0)

    def test_images_with_preserves_order(self):
        found = self.index.images_with(1, self.images)
        self.assertEqual([os.path.basename(p) for p in found], ["a.png", "b.png"])

    def test_duplicate_boxes_count_once(self):
        # a.png'de iki tane 0 var ama sınıf kümesi tekil olmalı
        self.assertEqual(len(self.index.classes_for(self.path("a.png"))), 2)

    def test_build_without_label_dir_is_safe(self):
        index = LabelIndex()
        index.build(self.images, os.path.join(self.dir, "olmayan"))
        self.assertEqual(len(index), len(self.images))
        self.assertEqual(index.count_with(0), 0)

    def test_rebuild_replaces_previous_content(self):
        write_label(os.path.join(self.labels, "a.txt"), [2])
        self.index.build(self.images, self.labels)
        self.assertEqual(self.index.classes_for(self.path("a.png")), frozenset({2}))
        self.assertEqual(self.index.count_with(0), 0)


class TestIncrementalUpdate(IndexTestCase):
    def test_set_for_replaces_one_image(self):
        self.index.set_for(self.path("a.png"), [3])
        self.assertEqual(self.index.classes_for(self.path("a.png")), frozenset({3}))
        self.assertEqual(self.index.classes_for(self.path("b.png")), frozenset({1}))

    def test_set_for_accepts_a_generator(self):
        self.index.set_for(self.path("a.png"), (i for i in (1, 1, 2)))
        self.assertEqual(self.index.classes_for(self.path("a.png")),
                         frozenset({1, 2}))

    def test_set_for_empty_clears_marks(self):
        self.index.set_for(self.path("a.png"), [])
        self.assertFalse(self.index.contains(self.path("a.png"), 0))

    def test_refresh_from_disk_picks_up_external_change(self):
        write_label(os.path.join(self.labels, "b.txt"), [0, 0])
        self.index.refresh_from_disk(self.path("b.png"), self.labels)
        self.assertEqual(self.index.classes_for(self.path("b.png")), frozenset({0}))


class TestStaysInSyncWithDisk(IndexTestCase):
    """Sınıf silme/taşıma sonrası indeks ile disk aynı şeyi söylemeli."""

    def assert_matches_disk(self):
        fresh = LabelIndex()
        fresh.build(self.images, self.labels)
        for path in self.images:
            self.assertEqual(self.index.classes_for(path),
                             fresh.classes_for(path),
                             f"indeks {os.path.basename(path)} icin diskten sapti")

    def test_reassign_keeps_index_in_sync(self):
        yolo_io.reassign_label_files(self.labels, 0, 1)
        self.index.rename_class(0, 1)
        self.assert_matches_disk()

    def test_class_removal_mapping_keeps_index_in_sync(self):
        # 0. sınıf siliniyor: 1 -> 0 kayıyor, 0'lı kutular siliniyor
        mapping = {0: None, 1: 0}
        yolo_io.remap_label_files(self.labels, mapping)
        self.index.apply_mapping(mapping)
        self.assert_matches_disk()

    def test_removal_drops_class_entirely(self):
        self.index.apply_mapping({1: None})
        self.assertEqual(self.index.count_with(1), 0)
        self.assertEqual(self.index.classes_for(self.path("a.png")), frozenset({0}))

    def test_rename_to_same_id_is_a_no_op(self):
        before = self.index.classes_for(self.path("a.png"))
        self.index.rename_class(1, 1)
        self.assertEqual(self.index.classes_for(self.path("a.png")), before)

    def test_clear_empties_everything(self):
        self.index.clear()
        self.assertEqual(len(self.index), 0)


class TestQueriesNeverTouchDisk(unittest.TestCase):
    """
    İndeksin varlık sebebi hız. Bunu doğrudan ölçmek yerine kanıtlıyoruz:
    indeks kurulduktan sonra etiket dosyalarını okumayı imkânsız hâle
    getiriyoruz; sorgular yine de doğru cevap veriyorsa disk okunmuyor.
    """

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.labels = os.path.join(self.dir, "labels")
        os.makedirs(self.labels)
        self.images = []
        for i in range(50):
            path = os.path.join(self.dir, f"img{i:03d}.png")
            with open(path, "wb") as handle:
                handle.write(b"x")
            self.images.append(path)
            write_label(os.path.join(self.labels, f"img{i:03d}.txt"), [i % 3])
        self.index = LabelIndex()
        self.index.build(self.images, self.labels)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_queries_do_not_touch_disk(self):
        original = yolo_io.load_raw

        def explode(*args, **kwargs):
            raise AssertionError("sorgu sirasinda disk okundu")

        yolo_io.load_raw = explode
        try:
            hits = [p for p in self.images if self.index.contains(p, 1)]
            self.assertEqual(len(hits), 17)
            self.assertEqual(self.index.count_with(2), 16)
        finally:
            yolo_io.load_raw = original


# ============================================ toplu sınıf değiştirme (kapsam C)
class TestDatasetWideReassign(unittest.TestCase):
    """
    Kapsam C'nin diske yansıyan kısmı: klasördeki tüm .txt dosyalarında
    sınıf değiştirme. Yalnızca ilk alan değişmeli; koordinatlar, satır sırası
    ve tanımadığımız ek sütunlar olduğu gibi kalmalı.
    """

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.a = os.path.join(self.dir, "a.txt")
        self.b = os.path.join(self.dir, "b.txt")
        write_label(self.a, [0, 2, 0])
        write_label(self.b, [1])

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_only_target_class_changes(self):
        changed = yolo_io.reassign_label_files(self.dir, 0, 2)
        self.assertEqual(changed, 1)             # yalnızca a.txt dokunuldu
        self.assertEqual(ids_in(self.a), [2, 2, 2])
        self.assertEqual(ids_in(self.b), [1])    # b.txt'de 0 yok, değişmedi

    def test_coordinates_survive_untouched(self):
        before = yolo_io.load_raw(self.a)
        yolo_io.reassign_label_files(self.dir, 0, 5)
        after = yolo_io.load_raw(self.a)
        self.assertEqual(len(before), len(after))
        for old, new in zip(before, after):
            self.assertEqual(old[1:], new[1:])   # x, y, w, h aynı

    def test_row_order_is_preserved(self):
        yolo_io.reassign_label_files(self.dir, 2, 3)
        self.assertEqual(ids_in(self.a), [0, 3, 0])

    def test_same_id_is_a_no_op(self):
        self.assertEqual(yolo_io.reassign_label_files(self.dir, 1, 1), 0)
        self.assertEqual(ids_in(self.b), [1])

    def test_backup_written_when_requested(self):
        yolo_io.reassign_label_files(self.dir, 0, 4, backup=True)
        backups = yolo_io.list_backups(self.a)
        self.assertEqual(len(backups), 1)
        # Yedek, kaydırma da uygulandığı için yeni kimlikleri taşır; önemli
        # olan kutu geometrisinin korunması
        self.assertEqual(len(yolo_io.load_raw(backups[0])), 3)

    def test_no_backup_by_default(self):
        yolo_io.reassign_label_files(self.dir, 0, 4)
        self.assertEqual(yolo_io.list_backups(self.a), [])

    def test_classes_txt_is_never_rewritten(self):
        classes_path = os.path.join(self.dir, "classes.txt")
        yolo_io.save_classes(classes_path, ["aku", "kapak", "govde"])
        yolo_io.reassign_label_files(self.dir, 0, 1)
        self.assertEqual(yolo_io.load_classes(classes_path),
                         ["aku", "kapak", "govde"])

    def test_malformed_lines_survive(self):
        broken = os.path.join(self.dir, "broken.txt")
        with open(broken, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("0 0.5 0.5 0.2 0.2\nbozuk satir\n")
        yolo_io.reassign_label_files(self.dir, 0, 1)
        with open(broken, encoding="utf-8") as handle:
            content = handle.read()
        self.assertIn("bozuk satir", content)     # veri kaybı yok
        self.assertTrue(content.startswith("1 "))


class TestCountClassUsage(unittest.TestCase):
    """Toplu değişiklikten önce kullanıcıya gösterilen sayılar."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        write_label(os.path.join(self.dir, "a.txt"), [0, 1, 0])
        write_label(os.path.join(self.dir, "b.txt"), [1])
        write_label(os.path.join(self.dir, "c.txt"), [])

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_counts_files_and_boxes_separately(self):
        self.assertEqual(yolo_io.count_class_usage(self.dir, 0), (1, 2))
        self.assertEqual(yolo_io.count_class_usage(self.dir, 1), (2, 2))

    def test_unused_class_is_zero(self):
        self.assertEqual(yolo_io.count_class_usage(self.dir, 7), (0, 0))

    def test_empty_file_does_not_count(self):
        files, boxes = yolo_io.count_class_usage(self.dir, 0)
        self.assertEqual((files, boxes), (1, 2))   # c.txt boş, sayılmaz


if __name__ == "__main__":
    unittest.main(verbosity=2)
