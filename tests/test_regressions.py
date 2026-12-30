"""
Denetimde bulunan hataların regresyon testleri (Qt gerektirmez).

Her test tek bir hatayı kilitler ve başlığında hatanın KULLANICIYA NASIL
GÖRÜNDÜĞÜ yazar — bir test ilerde kırmızıya dönerse, neyin yeniden bozulduğu
kodu okumadan anlaşılsın diye.

Arayüz tarafındaki regresyonlar tests/test_gui.py içindedir.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                   # noqa: E402

from app import converters, dataset, imaging, inference, yolo_io  # noqa: E402


def write_label(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for cid, xc, yc, w, h in rows:
            handle.write(f"{cid} {xc} {yc} {w} {h}\n")


def ids_in(path):
    return [row[0] for row in yolo_io.load_raw(path)]


class TempCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)


# ======================================================== yedekleme
class TestBackupsBelongToTheirOwnFile(TempCase):
    """
    Hata: 'scan.jpg' ve 'scan.2.jpg' bir arada olduğunda biri diğerinin
    yedeklerini siliyor, 'yedekten geri yükle' başka resmin kutularını
    açıyordu. Bir Ctrl+S sonrası veri gerçekten kayboluyordu.
    """

    def test_similar_names_do_not_share_backups(self):
        first = os.path.join(self.dir, "scan.txt")
        second = os.path.join(self.dir, "scan.2.txt")
        write_label(first, [(0, .5, .5, .2, .2)])
        write_label(second, [(1, .5, .5, .2, .2)])

        for _ in range(5):
            yolo_io.backup_label(second)
        before = len(yolo_io.list_backups(second))
        yolo_io.backup_label(first)

        self.assertEqual(len(yolo_io.list_backups(second)), before,
                         "'scan' kaydı 'scan.2' yedeklerini silmemeli")
        self.assertEqual(len(yolo_io.list_backups(first)), 1)

    def test_restore_list_never_mixes_files(self):
        first = os.path.join(self.dir, "scan.txt")
        second = os.path.join(self.dir, "scan.2.txt")
        write_label(first, [(0, .5, .5, .2, .2)])
        write_label(second, [(1, .3, .3, .1, .1)])
        yolo_io.backup_label(first)
        yolo_io.backup_label(second)

        for path in yolo_io.list_backups(first):
            self.assertEqual(ids_in(path), [0], "yanlış dosyanın yedeği listelendi")
        for path in yolo_io.list_backups(second):
            self.assertEqual(ids_in(path), [1])

    def test_rapid_saves_keep_five_versions(self):
        """Hata: damga saniye çözünürlüklüydü; 5 sürüm sözü 1'e düşüyordu."""
        path = os.path.join(self.dir, "a.txt")
        for index in range(8):
            write_label(path, [(index, .5, .5, .2, .2)])
            yolo_io.backup_label(path, keep=5)
        backups = yolo_io.list_backups(path)
        self.assertEqual(len(backups), 5)
        # Beşi de FARKLI sürümler olmalı, aynı dosyanın kopyası değil
        contents = {tuple(ids_in(p)) for p in backups}
        self.assertEqual(len(contents), 5)

    def test_backups_follow_class_renumbering(self):
        """
        Hata: sınıf silinince diskteki etiketler kayıyor ama yedekler eski
        kimlikleri taşımaya devam ediyordu; eski bir yedeği geri yüklemek
        artık başka bir sınıfı gösteren kutular üretiyordu.
        """
        path = os.path.join(self.dir, "a.txt")
        write_label(path, [(2, .5, .5, .2, .2)])
        yolo_io.backup_label(path)
        yolo_io.remap_label_files(self.dir, {0: None, 1: 0, 2: 1})

        self.assertEqual(ids_in(path), [1])
        for backup in yolo_io.list_backups(path):
            self.assertEqual(ids_in(backup), [1],
                             "yedek de yeni numaralandırmayı izlemeli")


# ======================================================== etiket okuma
class TestLabelReadingIsStrict(TempCase):
    def test_nan_never_becomes_a_full_frame_box(self):
        """
        Hata: NaN her karşılaştırmayı geçiyordu; bir aç-kaydet turundan sonra
        tam ekran kaplayan kalıcı bir kutuya dönüşüyordu.
        """
        path = os.path.join(self.dir, "a.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("0 nan nan 0.2 0.2\n0 0.5 0.5 0.3 0.3\n")
        rows = yolo_io.load_raw(path)
        self.assertEqual(len(rows), 1, "NaN satırı elenmeliydi")
        self.assertEqual(rows[0][1:], (0.5, 0.5, 0.3, 0.3))

    def test_infinite_values_rejected(self):
        path = os.path.join(self.dir, "a.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("0 inf 0.5 0.2 0.2\n")
        self.assertEqual(yolo_io.load_raw(path), [])

    def test_blank_line_in_classes_does_not_shift_ids(self):
        """
        Hata: classes.txt'teki boş satır atılıyordu. Sınıf kimliği satır
        numarası olduğu için araya düşen tek bir boş satır, kendisinden
        sonraki HER etiketi bir sınıf kaydırıyordu.
        """
        path = os.path.join(self.dir, "classes.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("kopek\nkedi\n\nkus\nat\n")
        names = yolo_io.load_classes(path)
        self.assertEqual(names, ["kopek", "kedi", "", "kus", "at"])
        self.assertEqual(names[3], "kus", "3 numaralı kimlik 'kus' olmalı")

    def test_trailing_blank_lines_are_trimmed(self):
        path = os.path.join(self.dir, "classes.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("a\nb\n\n\n")
        self.assertEqual(yolo_io.load_classes(path), ["a", "b"])


class TestAtomicWrites(TempCase):
    """
    Hata: dosyalar doğrudan üzerine yazılıyordu; yazma yarıda kalırsa
    (disk dolu, çökme) eski iyi dosya yarım bir dosyayla değişiyordu.
    """

    def test_failed_write_leaves_previous_content(self):
        path = os.path.join(self.dir, "proje.json")
        yolo_io._atomic_write(path, json.dumps({"saglam": True}))

        class Patlayan:
            def __str__(self):
                raise RuntimeError("yazma sırasında hata")

        with self.assertRaises(Exception):
            yolo_io._atomic_write(path, json.dumps({"x": Patlayan()}))

        with open(path, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), {"saglam": True})

    def test_no_temporary_files_left_behind(self):
        path = os.path.join(self.dir, "a.txt")
        yolo_io._atomic_write(path, "icerik\n")
        leftovers = [n for n in os.listdir(self.dir) if n.startswith(".tmp-")]
        self.assertEqual(leftovers, [])


# ======================================================== COCO / VOC
class TestCocoImportKeepsMeaning(TempCase):
    """
    Hata: COCO içe aktarma classes.txt'i gelen dosyanın sırasıyla eziyordu.
    Diskteki .txt dosyaları bit bit aynı kalıyor ama BAŞKA sınıfları
    göstermeye başlıyordu — fark edilmesi neredeyse imkânsız bir bozulma.
    """

    def setUp(self):
        super().setUp()
        self.labels = os.path.join(self.dir, "labels")
        os.makedirs(self.labels)

    def coco(self, categories, images=(), annotations=()):
        path = os.path.join(self.dir, "in.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"categories": categories, "images": list(images),
                       "annotations": list(annotations)}, handle)
        return path

    def test_existing_class_ids_survive_import(self):
        yolo_io.save_classes(os.path.join(self.labels, "classes.txt"),
                             ["kopek", "kedi"])
        old = os.path.join(self.labels, "eski.txt")
        write_label(old, [(1, .3, .3, .4, .4)])          # 1 = kedi

        path = self.coco([{"id": 1, "name": "kedi"}, {"id": 2, "name": "kopek"}])
        result = converters.import_coco(path, self.labels, ["kopek", "kedi"])

        self.assertEqual(result["class_names"][:2], ["kopek", "kedi"],
                         "mevcut sıra korunmalı")
        self.assertEqual(ids_in(old), [1], "eski etiketin anlamı değişmemeli")
        self.assertEqual(
            yolo_io.load_classes(os.path.join(self.labels, "classes.txt"))[:2],
            ["kopek", "kedi"])

    def test_new_categories_are_appended(self):
        path = self.coco([{"id": 1, "name": "yeni"}])
        result = converters.import_coco(path, self.labels, ["kopek", "kedi"])
        self.assertEqual(result["class_names"], ["kopek", "kedi", "yeni"])

    def test_stem_collision_is_reported_not_silent(self):
        """
        Hata: 'kare.jpg' ve 'kare.png' aynı 'kare.txt'ye denk geliyordu.
        İkincisi birincisini eziyor, özet ise ikisini de başarılı sayıyordu.
        """
        images = [{"id": 1, "file_name": "kare.jpg", "width": 100, "height": 100},
                  {"id": 2, "file_name": "kare.png", "width": 100, "height": 100}]
        annotations = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
                       {"image_id": 2, "category_id": 1, "bbox": [50, 50, 20, 20]}]
        path = self.coco([{"id": 1, "name": "a"}], images, annotations)
        result = converters.import_coco(path, self.labels)
        self.assertEqual(result["collisions"], ["kare.png"])
        self.assertEqual(result["images"], 1, "yalnızca bir dosya yazıldı")

    def test_out_of_frame_box_is_skipped_not_written_degenerate(self):
        """Hata: kare dışındaki kutu sıfır alanlı bir satır olarak yazılıyordu."""
        images = [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}]
        annotations = [{"image_id": 1, "category_id": 1, "bbox": [200, 10, 30, 30]}]
        path = self.coco([{"id": 1, "name": "a"}], images, annotations)
        result = converters.import_coco(path, self.labels)
        self.assertEqual(result["skipped"], 1)
        with open(os.path.join(self.labels, "a.txt"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "")

    def test_image_without_id_does_not_abort_import(self):
        """Hata: kimliksiz tek bir kayıt tüm içe aktarmayı KeyError ile düşürüyordu."""
        images = [{"file_name": "kimliksiz.jpg", "width": 10, "height": 10},
                  {"id": 2, "file_name": "saglam.jpg", "width": 100, "height": 100}]
        annotations = [{"image_id": 2, "category_id": 1, "bbox": [10, 10, 20, 20]}]
        path = self.coco([{"id": 1, "name": "a"}], images, annotations)
        result = converters.import_coco(path, self.labels)      # patlamamalı
        self.assertEqual(result["annotations"], 1)
        self.assertTrue(os.path.isfile(os.path.join(self.labels, "saglam.txt")))


class TestVocBounds(TempCase):
    """
    Hata: VOC dışa aktarımı xmax/ymax'e de 1 ekliyordu. Her kutu bir piksel
    büyüyor, tam kadraj kutusu resmin dışına taşıyordu (640 px resimde
    xmax=641). Uygulama kendi okurken dörtten de 1 çıkardığı için hata
    içeride görünmüyor, sadece dosyayı alan ekipte ortaya çıkıyordu.
    """

    def setUp(self):
        super().setUp()
        self.labels = os.path.join(self.dir, "labels")
        os.makedirs(self.labels)
        self.image = os.path.join(self.dir, "a.jpg")
        open(self.image, "wb").close()
        self.out = os.path.join(self.dir, "voc")

    def export(self, rows, size=(640, 480)):
        write_label(os.path.join(self.labels, "a.txt"), rows)
        converters.export_voc([self.image], self.labels, ["nesne"],
                              lambda p: size, self.out)
        import xml.etree.ElementTree as ET
        root = ET.parse(os.path.join(self.out, "a.xml")).getroot()
        box = root.find("object/bndbox")
        return {tag: int(box.find(tag).text)
                for tag in ("xmin", "ymin", "xmax", "ymax")}

    def test_full_frame_box_stays_inside_declared_size(self):
        box = self.export([(0, 0.5, 0.5, 1.0, 1.0)])
        self.assertLessEqual(box["xmax"], 640, "xmax resim genişliğini aşmamalı")
        self.assertLessEqual(box["ymax"], 480)
        self.assertEqual(box["xmin"], 1)
        self.assertEqual(box["ymin"], 1)

    def test_inclusive_width_matches_pixel_width(self):
        # 640x480'de 0..64 piksel genişliğinde bir kutu
        box = self.export([(0, 32.0 / 640, 0.5, 64.0 / 640, 0.2)])
        inclusive = box["xmax"] - box["xmin"] + 1
        self.assertEqual(inclusive, 64)

    def test_round_trip_through_voc_is_lossless(self):
        rows = [(0, 0.25, 0.4, 0.3, 0.2)]
        self.export(rows)
        back = os.path.join(self.dir, "geri")
        os.makedirs(back)
        converters.import_voc(self.out, back, ["nesne"])
        original = yolo_io.load_raw(os.path.join(self.labels, "a.txt"))[0]
        restored = yolo_io.load_raw(os.path.join(back, "a.txt"))[0]
        for before, after in zip(original[1:], restored[1:]):
            self.assertAlmostEqual(before, after, places=2)


# ======================================================== bölme
class TestSplitKeepsValidation(unittest.TestCase):
    """
    Hata: katmanlar bağımsız yuvarlandığı için doğrulama bölmesi tamamen boş
    kalabiliyordu. data.yaml boş bir klasörü gösteriyor, model doğrulamasız
    eğitiliyor ve bu ancak eğitim bittiğinde fark ediliyordu.
    """

    def build(self, classes, per_class):
        return [(f"c{c}_{i}.jpg", (c,))
                for c in range(classes) for i in range(per_class)]

    def test_small_dataset_still_gets_a_validation_set(self):
        split = dataset.stratified_split(self.build(10, 2), (70, 20, 10), seed=1)
        self.assertGreater(len(split["val"]), 0, "doğrulama bölmesi boş kalamaz")
        self.assertEqual(len(split["train"]), 14)
        self.assertEqual(len(split["val"]), 4)
        self.assertEqual(len(split["test"]), 2)

    def test_ratios_are_honoured_on_larger_sets(self):
        split = dataset.stratified_split(self.build(20, 25), (70, 20, 10), seed=1)
        self.assertEqual(len(split["train"]), 350)
        self.assertEqual(len(split["val"]), 100)
        self.assertEqual(len(split["test"]), 50)

    def test_no_image_is_lost_or_duplicated(self):
        for count in range(0, 40):
            for ratios in ((70, 20, 10), (80, 10, 10), (50, 50, 0), (100, 0, 0)):
                items = [(f"x{i}.jpg", (i % 5,)) for i in range(count)]
                split = dataset.stratified_split(items, ratios, seed=3)
                everything = split["train"] + split["val"] + split["test"]
                self.assertEqual(len(everything), count)
                self.assertEqual(len(set(everything)), count)

    def test_split_is_reproducible(self):
        items = self.build(4, 15)
        self.assertEqual(dataset.stratified_split(items, (70, 20, 10), seed=7),
                         dataset.stratified_split(items, (70, 20, 10), seed=7))


# ======================================================== çıkarım
class TestInferenceCorrectness(unittest.TestCase):
    @staticmethod
    def tensor(rows, attributes, anchors=50):
        out = np.zeros((1, attributes, anchors), np.float32)
        for index, values in enumerate(rows):
            out[0, :, index] = values
        return out

    def test_nms_runs_before_clipping(self):
        """
        Hata: kutular önce resme kırpılıyordu. Resmin dışında birbirinden
        ayrı duran iki kutu, kırpıldıktan sonra üst üste biniyor ve gerçek
        bir kenar tespiti bastırılıyordu.
        """
        rows = []
        for (x1, y1, x2, y2), score in ((((500, -1000, 700, 20)), 0.90),
                                        (((500, -5, 700, 22)), 0.80)):
            rows.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, score, 0.0])
        detections = inference.postprocess(
            self.tensor(rows, 6), 1.0, 0.0, 0.0, 2000, 100,
            0.25, 0.45, num_classes=2)
        self.assertEqual(len(detections), 2)

    def test_genuinely_overlapping_boxes_still_suppressed(self):
        rows = []
        for (x1, y1, x2, y2), score in ((((100, 100, 300, 300)), 0.90),
                                        (((105, 105, 305, 305)), 0.80)):
            rows.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, score, 0.0])
        detections = inference.postprocess(
            self.tensor(rows, 6), 1.0, 0.0, 0.0, 640, 640,
            0.25, 0.45, num_classes=2)
        self.assertEqual(len(detections), 1)

    def test_class_aware_nms_handles_negative_coordinates(self):
        """Hata: kaydırma yalnızca en büyük koordinata bakıyordu."""
        boxes = np.array([[-1000, -1000, 10, 10], [-1000, -1000, 10, 10]], np.float32)
        keep = inference.class_aware_nms(boxes, [0.9, 0.8], [0, 1], 0.45)
        self.assertEqual(sorted(keep), [0, 1], "farklı sınıflar birbirini bastırmamalı")

    def test_rectangular_model_input_is_supported(self):
        """Hata: imgsz=[480,640] ile dışa aktarılmış model her çağrıda patlıyordu."""
        image = np.zeros((300, 400, 3), np.uint8)
        canvas, ratio, pad_x, pad_y = inference.letterbox(image, (480, 640))
        self.assertEqual(canvas.shape[:2], (480, 640))
        square, *_ = inference.letterbox(image, 640)
        self.assertEqual(square.shape[:2], (640, 640))

    def test_rectangular_letterbox_round_trips(self):
        image = np.zeros((300, 400, 3), np.uint8)
        _, ratio, pad_x, pad_y = inference.letterbox(image, (480, 640))
        original = np.array([[10.0, 20.0, 310.0, 240.0]], np.float32)
        mapped = original * ratio + np.array([pad_x, pad_y, pad_x, pad_y], np.float32)
        back = inference.scale_boxes(mapped, ratio, pad_x, pad_y, 400, 300)
        np.testing.assert_allclose(back, original, atol=0.01)

    def test_implausible_scores_produce_no_detections(self):
        """
        Hata: NMS'i modele gömen 'end2end' dışa aktarımı, xyxy+skor+sınıf
        sütunlarını sınıf puanı sanıp uydurma kutular üretiyordu — üstelik
        1'in üzerinde güvenle.
        """
        out = np.zeros((1, 300, 6), np.float32)
        out[0, 0] = [100, 150, 300, 400, 0.9, 7.0]
        detections = inference.postprocess(out, 1.0, 0.0, 0.0, 640, 640,
                                           0.25, 0.45, num_classes=80)
        self.assertEqual(detections, [])

    def test_objectness_layout_is_exact_when_names_are_known(self):
        rows = [[200, 300, 100, 120, 0.95, 0.0, 0.0, 0.60]]
        _, scores, classes = inference.decode_output(
            self.tensor(rows, 8), 0.25, num_classes=3)
        self.assertAlmostEqual(float(scores[0]), 0.95 * 0.60, places=5)
        self.assertEqual(int(classes[0]), 2)

    def test_layout_ambiguity_is_detectable(self):
        self.assertTrue(inference.layout_is_ambiguous(8, None))
        self.assertFalse(inference.layout_is_ambiguous(8, 4))


class TestMagneticSnapAccuracy(unittest.TestCase):
    """
    Hata: np.gradient merkezi fark aldığı için keskin kenar iki piksele eşit
    enerji bırakıyor, argmax küçük indeksi seçiyordu. Dört kenar birden bir
    piksel yukarı-sola kayıyor; sağ ve alt kenarlar nesnenin son sütun ve
    satırını kesiyordu.
    """

    def snap(self, box, image_size=(300, 400)):
        x1, y1, x2, y2 = box
        image = np.zeros((image_size[0], image_size[1], 3), np.uint8)
        image[y1:y2, x1:x2] = 240
        return imaging.snap_box(image, x1 - 3, y1 - 3, x2 + 3, y2 + 3)

    def test_edges_land_exactly_on_the_object(self):
        for box in ((50, 40, 150, 120), (20, 20, 80, 80),
                    (100, 60, 180, 140), (37, 53, 311, 241)):
            self.assertEqual(self.snap(box), tuple(float(v) for v in box), box)

    def test_dark_object_on_light_background(self):
        image = np.full((200, 200, 3), 240, np.uint8)
        image[50:150, 60:140] = 10
        self.assertEqual(imaging.snap_box(image, 57, 47, 143, 153),
                         (60.0, 50.0, 140.0, 150.0))

    def test_snapping_is_a_fixed_point(self):
        first = self.snap((50, 40, 150, 120))
        image = np.zeros((300, 400, 3), np.uint8)
        image[40:120, 50:150] = 240
        second = imaging.snap_box(image, *first)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestSelfTest(unittest.TestCase):
    """
    `--selftest`: arayüz açmadan kurulumu denetler.

    Neden kilitleniyor: `--windowed` .exe'nin konsolu yok, bu yüzden
    "pencere açıldı" ile "onnxruntime gerçekten gömüldü" aynı şey değil.
    Derlemeden hemen sonra bunu kanıtlayan tek şey bu mod.
    """

    def _run(self, args):
        import subprocess
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        return subprocess.run([sys.executable, os.path.join(root, "main.py")] + args,
                              capture_output=True, text=True, env=env, timeout=180)

    def test_selftest_runs_without_opening_a_window(self):
        out = self._run(["--selftest"])
        self.assertIn("oz denetim", out.stdout)
        self.assertIn("SONUC:", out.stdout)

    def test_report_is_written_to_the_given_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "rapor.txt")
            self._run(["--selftest", target])
            self.assertTrue(os.path.exists(target), "rapor dosyası yazılmalı")
            with open(target, encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("Model ile tahmin", text)
            self.assertIn("Model egitimi", text)

    def test_exit_code_reports_missing_inference(self):
        """onnxruntime varsa 0, yoksa 0 olmayan bir kod dönmeli."""
        out = self._run(["--selftest"])
        try:
            import onnxruntime  # noqa: F401
            expected = 0
        except Exception:
            expected = 1
        self.assertEqual(out.returncode, expected)

    def test_report_names_both_prediction_and_training(self):
        # Eğitimin exe'nin İÇİNDE olmadığı raporda açıkça yazmalı: kullanıcı
        # "exe'de torch yok" diye hata sanmasın.
        out = self._run(["--selftest"])
        self.assertIn("ayri bir Python ortaminda", out.stdout)
