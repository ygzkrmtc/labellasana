"""
Otomatik etiketleme döngüsü, SAM maske üretimi ve gömülü çalışma ortamı.

Bu üçü aynı dosyada çünkü hepsi aynı soruyu farklı yerden soruyor:
"kullanıcı hiçbir şey seçmeden doğru şey oluyor mu?"
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import autolabel, dataset, segmentation, training, yolo_io  # noqa: E402


def write_label(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(" ".join(str(v) for v in row) + "\n")


def make_images(folder, count):
    paths = []
    for i in range(count):
        path = os.path.join(folder, f"img{i}.png")
        with open(path, "wb") as handle:
            handle.write(b"\x89PNG\r\n\x1a\n")
        paths.append(path)
    return paths


# ======================================================= segment biçimi
class TestSegmentFormat(unittest.TestCase):
    def test_four_numbers_is_a_box_not_a_polygon(self):
        """
        En kritik ayrım: 4 sayı kutudur.

        Poligon sayılırsa her kutu iki noktalı bozuk bir maske gibi okunur
        ve karışık klasör sessizce bozulur.
        """
        self.assertFalse(segmentation.is_segment_line([0.1, 0.2, 0.3, 0.4]))
        self.assertIsNone(segmentation.parse_segment_line("0 0.1 0.2 0.3 0.4"))

    def test_six_numbers_is_the_smallest_polygon(self):
        self.assertTrue(segmentation.is_segment_line([0.1] * 6))
        parsed = segmentation.parse_segment_line("2 0.1 0.1 0.5 0.1 0.5 0.6")
        self.assertEqual(parsed[0], 2)
        self.assertEqual(len(parsed[1]), 6)

    def test_odd_number_of_values_is_rejected(self):
        # Yarım nokta diye bir şey yok; kabul etmek kaydırılmış maske demek.
        self.assertFalse(segmentation.is_segment_line([0.1] * 7))
        self.assertIsNone(segmentation.parse_segment_line("0 " + " ".join(["0.1"] * 7)))

    def test_values_are_clamped_into_the_image(self):
        line = segmentation.format_segment_line(0, [-0.5, 0.2, 1.7, 0.3, 0.4, 0.5])
        values = [float(v) for v in line.split()[1:]]
        self.assertTrue(all(0.0 <= v <= 1.0 for v in values))

    def test_negative_class_is_rejected(self):
        self.assertIsNone(segmentation.parse_segment_line("-1 0.1 0.1 0.5 0.1 0.5 0.6"))

    def test_non_finite_values_are_rejected(self):
        self.assertIsNone(segmentation.parse_segment_line("0 nan 0.1 0.5 0.1 0.5 0.6"))

    def test_round_trip_through_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.txt")
            items = [(0, [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9]),
                     (1, [0.2, 0.2, 0.4, 0.2, 0.3, 0.5])]
            segmentation.save_segments(path, items, backup=False)
            back = segmentation.load_segments(path)
            self.assertEqual([c for c, _ in back], [0, 1])
            self.assertEqual(len(back[0][1]), 8)

    def test_boxes_and_polygons_coexist_in_one_file(self):
        """Maske üretimi kutuları SİLMEZ: geri dönüş mümkün kalmalı."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.txt")
            write_label(path, [[0, 0.5, 0.5, 0.2, 0.2]])
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(segmentation.format_segment_line(
                    0, [0.4, 0.4, 0.6, 0.4, 0.6, 0.6]) + "\n")
            boxes, polys = segmentation.counts(path)
            self.assertEqual((boxes, polys), (1, 1))

    def test_polygon_converts_back_to_its_bounding_box(self):
        xc, yc, w, h = segmentation.polygon_to_box(
            [0.2, 0.3, 0.6, 0.3, 0.6, 0.7, 0.2, 0.7])
        self.assertAlmostEqual(xc, 0.4, places=6)
        self.assertAlmostEqual(yc, 0.5, places=6)
        self.assertAlmostEqual(w, 0.4, places=6)
        self.assertAlmostEqual(h, 0.4, places=6)


class TestSimplify(unittest.TestCase):
    def test_short_polygon_is_untouched(self):
        points = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        self.assertEqual(segmentation.simplify(points, 64), points)

    def test_long_polygon_is_reduced_to_the_limit(self):
        points = [i / 1000.0 for i in range(1000)]       # 500 nokta
        reduced = segmentation.simplify(points, 32)
        self.assertEqual(len(reduced) // 2, 32)

    def test_reduced_polygon_keeps_its_extent(self):
        # Seyreltme şekli kabalaştırır ama nesneyi küçültmemeli.
        points = []
        for i in range(200):
            points.extend([i / 199.0, (i % 2) * 1.0])
        reduced = segmentation.simplify(points, 16)
        x1, y1, x2, y2 = segmentation.polygon_bounds(reduced)
        self.assertLess(x1, 0.1)
        self.assertGreater(x2, 0.9)


# ======================================================= maske iş planı
class TestMaskPlan(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.labels = os.path.join(self.dir, "labels")
        os.makedirs(self.labels)
        self.images = make_images(self.dir, 3)

    def tearDown(self):
        self.tmp.cleanup()

    def test_image_without_boxes_is_never_targeted(self):
        """
        İstemsiz SAM bütün sahneyi parçalara ayırır ve sınıfsız yüzlerce
        maske üretir. Bu, temizlemesi etiketlemekten uzun süren bir yığındır,
        bu yüzden kutusuz resim hedefe alınmaz.
        """
        write_label(os.path.join(self.labels, "img0.txt"), [[0, .5, .5, .2, .2]])
        plan = segmentation.plan(self.images, self.labels)
        self.assertEqual(plan["hedef"], [self.images[0]])
        self.assertEqual(len(plan["kutusuz"]), 2)

    def test_empty_label_file_counts_as_boxless(self):
        write_label(os.path.join(self.labels, "img0.txt"), [])
        plan = segmentation.plan(self.images, self.labels)
        self.assertIn(self.images[0], plan["kutusuz"])

    def test_already_masked_image_is_skipped(self):
        path = os.path.join(self.labels, "img0.txt")
        write_label(path, [[0, .5, .5, .2, .2]])
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("0 0.4 0.4 0.6 0.4 0.6 0.6\n")
        plan = segmentation.plan(self.images, self.labels)
        self.assertIn(self.images[0], plan["atlanan"])
        self.assertNotIn(self.images[0], plan["hedef"])

    def test_rerun_can_be_forced(self):
        path = os.path.join(self.labels, "img0.txt")
        write_label(path, [[0, .5, .5, .2, .2]])
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("0 0.4 0.4 0.6 0.4 0.6 0.6\n")
        plan = segmentation.plan(self.images, self.labels, only_missing=False)
        self.assertIn(self.images[0], plan["hedef"])

    def test_job_file_is_valid_json_with_absolute_paths(self):
        write_label(os.path.join(self.labels, "img0.txt"), [[0, .5, .5, .2, .2]])
        job_path = segmentation.write_job(self.dir, [self.images[0]], self.labels)
        with open(job_path, encoding="utf-8") as handle:
            job = json.load(handle)
        self.assertTrue(os.path.isabs(job["images"][0]))
        self.assertTrue(os.path.isabs(job["label_dir"]))

    def test_generated_script_is_valid_python(self):
        """Alt süreç betiği bozuksa hata ancak çalışma anında görülür."""
        import ast
        path = segmentation.script_path(self.dir)
        with open(path, encoding="utf-8") as handle:
            ast.parse(handle.read())

    def test_script_has_no_unreplaced_markers(self):
        path = segmentation.script_path(self.dir)
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        self.assertNotIn("{file_mark}", text)
        self.assertNotIn("{done_mark}", text)
        self.assertNotIn("{error_mark}", text)

    def test_progress_line_is_parsed(self):
        line = segmentation.MARK_FILE + r"C:\resim\a b.png::4"
        parsed = segmentation.parse_progress(line)
        self.assertEqual(parsed, (r"C:\resim\a b.png", 4))

    def test_unrelated_output_is_not_mistaken_for_progress(self):
        self.assertIsNone(segmentation.parse_progress("Ultralytics 8.3 yukleniyor"))


# ======================================================= hazırlık denetimi
class TestReadiness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.labels = os.path.join(self.dir, "labels")
        os.makedirs(self.labels)

    def tearDown(self):
        self.tmp.cleanup()

    def _dataset(self, per_image_rows):
        images = make_images(self.dir, len(per_image_rows))
        for image, rows in zip(images, per_image_rows):
            stem = os.path.splitext(os.path.basename(image))[0]
            if rows is None:
                continue                                  # .txt hiç yok
            write_label(os.path.join(self.labels, stem + ".txt"), rows)
        return images

    def test_too_few_images_blocks_training(self):
        images = self._dataset([[[0, .5, .5, .2, .2]]] * 3)
        state = autolabel.assess(images, self.labels, ["aku"])
        self.assertFalse(state.ready)
        self.assertTrue(any("en az" in r for r in state.blocking_reasons))

    def test_class_without_examples_blocks_training(self):
        images = self._dataset([[[0, .5, .5, .2, .2]]] * 15)
        state = autolabel.assess(images, self.labels, ["aku", "kapak"])
        self.assertFalse(state.ready)
        self.assertTrue(any("kapak" in r for r in state.blocking_reasons))

    def test_no_classes_blocks_training(self):
        images = self._dataset([[[0, .5, .5, .2, .2]]] * 20)
        state = autolabel.assess(images, self.labels, [])
        self.assertFalse(state.ready)

    def test_enough_data_is_ready(self):
        rows = [[0, .5, .5, .2, .2], [1, .3, .3, .1, .1]]
        images = self._dataset([rows] * 15)
        state = autolabel.assess(images, self.labels, ["aku", "kapak"])
        self.assertTrue(state.ready, state.blocking_reasons)

    def test_small_dataset_warns_without_blocking(self):
        rows = [[0, .5, .5, .2, .2], [1, .3, .3, .1, .1]]
        images = self._dataset([rows] * 12)
        state = autolabel.assess(images, self.labels, ["aku", "kapak"])
        self.assertTrue(state.ready)
        self.assertTrue(state.warnings)

    def test_empty_label_file_is_not_counted_as_labeled(self):
        """Boş .txt 'incelendi, nesne yok' demek: eğitim sayımına girmez."""
        images = self._dataset([[]] * 20)
        state = autolabel.assess(images, self.labels, ["aku"])
        self.assertEqual(state.labeled, 0)

    def test_missing_label_file_counts_as_unlabeled(self):
        images = self._dataset([None] * 7 + [[[0, .5, .5, .2, .2]]] * 3)
        state = autolabel.assess(images, self.labels, ["aku"])
        self.assertEqual(state.unlabeled, 7)
        self.assertEqual(state.labeled, 3)

    def test_imbalance_is_reported(self):
        rows_many = [[0, .5, .5, .2, .2]] * 30
        images = self._dataset([rows_many] * 14 + [[[1, .3, .3, .1, .1]] * 5])
        state = autolabel.assess(images, self.labels, ["aku", "kapak"])
        self.assertTrue(any("dengesiz" in w for w in state.warnings))

    def test_summary_lists_every_class(self):
        rows = [[0, .5, .5, .2, .2], [1, .3, .3, .1, .1]]
        images = self._dataset([rows] * 15)
        state = autolabel.assess(images, self.labels, ["aku", "kapak"])
        self.assertIn("aku", state.summary())
        self.assertIn("kapak", state.summary())


# ======================================================= döngü kararları
class TestCycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.labels = os.path.join(self.dir, "labels")
        os.makedirs(self.labels)

    def tearDown(self):
        self.tmp.cleanup()

    def _ready(self, labeled=20, unlabeled=0):
        return autolabel.Readiness(labeled, {0: 40, 1: 30}, ["a", "b"], unlabeled)

    def test_not_ready_asks_for_manual_labels(self):
        action, _ = autolabel.next_action(
            autolabel.Readiness(2, {0: 2}, ["a"], 50), False, 50)
        self.assertEqual(action, "etiketle")

    def test_ready_without_model_trains_first(self):
        action, message = autolabel.next_action(self._ready(), False, 100)
        self.assertEqual(action, "egit")
        self.assertIn("100", message)

    def test_model_with_pending_images_predicts(self):
        action, _ = autolabel.next_action(self._ready(), True, 40)
        self.assertEqual(action, "tahmin")

    def test_nothing_left_to_do(self):
        action, _ = autolabel.next_action(self._ready(), True, 0)
        self.assertEqual(action, "bitti")

    def test_pending_excludes_reviewed_background_images(self):
        """Boş .txt'li resme model kutu atmamalı: kullanıcı kararını bozar."""
        images = make_images(self.dir, 3)
        write_label(os.path.join(self.labels, "img0.txt"), [])
        write_label(os.path.join(self.labels, "img1.txt"), [[0, .5, .5, .2, .2]])
        pending = autolabel.pending_images(images, self.labels)
        self.assertEqual(pending, [images[2]])

    def test_cycle_plan_returns_everything_the_ui_needs(self):
        images = make_images(self.dir, 4)
        plan = autolabel.cycle_plan(images, self.labels, ["aku"])
        for key in ("readiness", "pending", "action", "message",
                    "blocking", "warnings"):
            self.assertIn(key, plan)
        self.assertEqual(len(plan["pending"]), 4)


class TestPredictionFiltering(unittest.TestCase):
    def test_noise_is_discarded(self):
        boxes, _ = autolabel.filter_predictions(
            [(0, 0.05, .5, .5, .1, .1)])
        self.assertEqual(boxes, [])

    def test_middling_confidence_is_kept_but_flagged(self):
        boxes, review = autolabel.filter_predictions(
            [(0, 0.35, .5, .5, .1, .1)])
        self.assertEqual(len(boxes), 1)
        self.assertTrue(review, "düşük güvenli tahmin incelemeye düşmeli")

    def test_high_confidence_needs_no_review(self):
        boxes, review = autolabel.filter_predictions(
            [(0, 0.9, .5, .5, .1, .1), (1, 0.8, .2, .2, .1, .1)])
        self.assertEqual(len(boxes), 2)
        self.assertFalse(review)

    def test_empty_result_is_sent_to_review(self):
        # Model hiçbir şey bulamadıysa resmi sessizce boş bırakmak yanlış:
        # gerçekten boş mu, model mi beceremedi — buna insan karar vermeli.
        boxes, review = autolabel.filter_predictions([])
        self.assertEqual(boxes, [])
        self.assertTrue(review)

    def test_all_noise_is_sent_to_review(self):
        boxes, review = autolabel.filter_predictions(
            [(0, 0.05, .5, .5, .1, .1), (0, 0.1, .3, .3, .1, .1)])
        self.assertEqual(boxes, [])
        self.assertTrue(review)

    def test_thresholds_are_adjustable(self):
        boxes, review = autolabel.filter_predictions(
            [(0, 0.35, .5, .5, .1, .1)], review_below=0.2, discard_below=0.1)
        self.assertEqual(len(boxes), 1)
        self.assertFalse(review)


# ======================================================= gömülü ortam
class TestBundledRuntime(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self._saved = training.app_dir

    def tearDown(self):
        training.app_dir = self._saved
        self.tmp.cleanup()

    def _fake_bundle(self, with_python=True, with_weights=True, with_cfg=True,
                     with_cuda=False):
        runtime = os.path.join(self.dir, "runtime")
        if with_python:
            pydir = os.path.join(runtime, "python")
            os.makedirs(pydir, exist_ok=True)
            name = "python.exe" if os.name == "nt" else "python"
            open(os.path.join(pydir, name), "wb").close()
        if with_weights:
            wdir = os.path.join(runtime, "weights")
            os.makedirs(wdir, exist_ok=True)
            for n in ("yolov8n.pt", "mobile_sam.pt"):
                open(os.path.join(wdir, n), "wb").close()
        if with_cfg:
            os.makedirs(os.path.join(runtime, "ultralytics_cfg"), exist_ok=True)
        if with_cuda:
            os.makedirs(os.path.join(runtime, "wheels", "cuda"), exist_ok=True)
        training.app_dir = lambda: self.dir

    def test_no_bundle_means_no_bundled_python(self):
        training.app_dir = lambda: self.dir
        self.assertIsNone(training.bundled_python())
        self.assertEqual(training.offline_env(), {})

    def test_bundled_python_is_found(self):
        self._fake_bundle()
        self.assertIsNotNone(training.bundled_python())

    def test_bundled_python_comes_first_among_candidates(self):
        """
        Sıra önemli: makinede ultralytics'li başka bir Python varsa bile
        uygulamayla gelen ortam tercih edilmeli, çünkü sürümleri birlikte
        test edilmiş olan odur.
        """
        self._fake_bundle()
        candidates = training.candidate_pythons("")
        self.assertEqual(os.path.normcase(candidates[0]),
                         os.path.normcase(training.bundled_python()))

    def test_base_model_resolves_to_the_bundled_file(self):
        """Çevrimdışı makinede şart: ad verilirse ultralytics indirmeye gider."""
        self._fake_bundle()
        resolved = training.resolve_base_model("yolov8n.pt")
        self.assertTrue(os.path.isabs(resolved))
        self.assertTrue(os.path.isfile(resolved))

    def test_unknown_model_name_is_left_alone(self):
        self._fake_bundle()
        self.assertEqual(training.resolve_base_model("yolov8x.pt"), "yolov8x.pt")

    def test_absolute_existing_path_is_preserved(self):
        self._fake_bundle()
        own = os.path.join(self.dir, "kendi.pt")
        open(own, "wb").close()
        self.assertEqual(training.resolve_base_model(own), own)

    def test_offline_env_disables_network_lookups(self):
        self._fake_bundle()
        env = training.offline_env()
        self.assertIn("YOLO_CONFIG_DIR", env)
        self.assertEqual(env.get("YOLO_OFFLINE"), "1")

    def test_subprocess_env_keeps_the_system_path(self):
        self._fake_bundle()
        env = training.subprocess_env()
        self.assertIn("PATH", {k.upper(): v for k, v in env.items()})

    def test_build_config_resolves_the_base_model(self):
        self._fake_bundle()
        config = training.build_config("d.yaml", self.dir,
                                       {"base_model": "yolov8n.pt", "epochs": 1})
        self.assertTrue(os.path.isfile(config["base_model"]))

    def test_cuda_upgrade_is_offline_only(self):
        self._fake_bundle(with_cuda=True)
        command = training.cuda_upgrade_command("py.exe")
        self.assertIn("--no-index", command,
                      "kapalı ağda pip internete çıkmamalı")
        self.assertIn("torch", command)

    def test_no_cuda_wheels_means_no_upgrade_offer(self):
        self._fake_bundle(with_cuda=False)
        self.assertIsNone(training.cuda_upgrade_command("py.exe"))

    def test_sam_weight_is_found_in_the_bundle(self):
        self._fake_bundle()
        self.assertTrue(segmentation.sam_available())

    def test_sam_falls_back_to_a_plain_name(self):
        training.app_dir = lambda: self.dir
        self.assertFalse(segmentation.sam_available())
        self.assertEqual(segmentation.resolve_sam_weight(), "mobile_sam.pt")

    def test_source_is_described_in_plain_language(self):
        self._fake_bundle()
        text = training.describe_training_source(training.bundled_python())
        self.assertIn("taşınabilir", text)


class TestSegmentDataYaml(unittest.TestCase):
    def test_task_is_recorded_in_the_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.yaml")
            dataset.write_data_yaml(path, tmp, ["aku"], task="segment")
            text = open(path, encoding="utf-8").read()
            self.assertIn("segment", text)
            self.assertIn("poligon", text)

    def test_detection_is_the_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.yaml")
            dataset.write_data_yaml(path, tmp, ["aku"])
            text = open(path, encoding="utf-8").read()
            self.assertIn("detect", text)
            self.assertIn("names: [aku]", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestBundleScript(unittest.TestCase):
    """
    Paket üretici betiğinin kendisi: hatası ancak 30 dakikalık bir indirmenin
    sonunda görülür, o yüzden statik denetimi burada yapılıyor.
    """

    def _source(self):
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "tools", "make_bundle.py")
        with open(path, encoding="utf-8") as handle:
            return path, handle.read()

    def test_script_parses(self):
        import ast
        _, text = self._source()
        ast.parse(text)

    def test_launcher_installs_cuda_without_network(self):
        """Kapalı ağda pip internete çıkarsa ilk açılış takılır."""
        import tools.make_bundle as mb
        self.assertIn("--no-index", mb.LAUNCHER)
        self.assertIn("--find-links", mb.LAUNCHER)

    def test_launcher_falls_back_to_cpu_without_nvidia(self):
        import tools.make_bundle as mb
        self.assertIn("nvidia-smi", mb.LAUNCHER)
        self.assertIn("cpu", mb.LAUNCHER)

    def test_gpu_check_runs_only_once(self):
        # Her açılışta pip çalıştırmak programı dakikalarca geciktirirdi.
        import tools.make_bundle as mb
        self.assertIn(".gpu_denetlendi", mb.LAUNCHER)

    def test_bundle_ships_the_weights_the_app_looks_for(self):
        """
        Paketin indirdiği adlar ile uygulamanın aradığı adlar aynı olmalı;
        biri değişirse çevrimdışı makinede model indirmeye kalkar.
        """
        import tools.make_bundle as mb
        self.assertIn(segmentation.DEFAULT_SAM_WEIGHT, mb.WEIGHT_URLS)
        for name in ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt"):
            self.assertIn(name, mb.WEIGHT_URLS)

    def test_bundle_includes_segmentation_base_models(self):
        import tools.make_bundle as mb
        self.assertTrue(any("-seg" in name for name in mb.WEIGHT_URLS))

    def test_training_packages_have_upper_bounds(self):
        # Üst sınırsız bırakmak "kurulum başarılı ama çalışmıyor" demek.
        import tools.make_bundle as mb
        for spec in mb.TRAIN_PACKAGES:
            self.assertIn("<", spec, f"{spec} üst sınırsız")

    def test_portable_python_is_the_embeddable_build(self):
        # Venv taşınabilir değil: mutlak yollar gömülü gelir.
        import tools.make_bundle as mb
        self.assertIn("embed", mb.PY_EMBED_URL)

    def test_readme_tells_the_user_what_to_run(self):
        import tools.make_bundle as mb
        self.assertIn("BASLAT.bat", mb.README)
        self.assertIn("--selftest", mb.README)
