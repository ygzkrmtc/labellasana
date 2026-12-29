"""
Python ortamı keşfi, model biçimleri ve model kütüphanesi testleri.

Buradaki fonksiyonlar "Model Eğit" penceresinin kullanıcıya "python.exe
seçiniz" demek zorunda kalmadan doğru ortamı bulmasını sağlar. Hepsi alt
süreç başlatmadan, yalnızca dosya sistemine bakarak çalışır — bu yüzden
testleri hızlı ve platformdan bağımsızdır.
"""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import inference, training          # noqa: E402


def make_env(root, name, layout="posix", packages=()):
    """Sahte bir Python ortamı kurar; yorumlayıcı dosyası gerçekten yaratılır."""
    env = os.path.join(root, name)
    if layout == "windows":
        bin_dir = os.path.join(env, "Scripts")
        exe = os.path.join(bin_dir, "python.exe")
        site = os.path.join(env, "Lib", "site-packages")
    else:
        bin_dir = os.path.join(env, "bin")
        exe = os.path.join(bin_dir, "python")
        site = os.path.join(env, "lib", "python3.11", "site-packages")
    os.makedirs(bin_dir, exist_ok=True)
    os.makedirs(site, exist_ok=True)
    with open(exe, "w") as handle:
        handle.write("")
    for package in packages:
        os.makedirs(os.path.join(site, package), exist_ok=True)
        with open(os.path.join(site, package, "__init__.py"), "w") as handle:
            handle.write("")
    return exe


class TestInterpreterLayout(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_prefix_strips_bin_and_scripts(self):
        posix = make_env(self.dir, "p", "posix")
        windows = make_env(self.dir, "w", "windows")
        self.assertEqual(training.interpreter_prefix(posix),
                         os.path.abspath(os.path.join(self.dir, "p")))
        self.assertEqual(training.interpreter_prefix(windows),
                         os.path.abspath(os.path.join(self.dir, "w")))

    def test_prefix_of_flat_install(self):
        """C:\\Python312\\python.exe gibi düz kurulumlarda kök, dosyanın klasörüdür."""
        flat = os.path.join(self.dir, "Python312")
        os.makedirs(flat)
        exe = os.path.join(flat, "python.exe")
        with open(exe, "w") as handle:
            handle.write("")
        self.assertEqual(training.interpreter_prefix(exe), os.path.abspath(flat))

    def test_site_packages_found_in_both_layouts(self):
        for layout in ("posix", "windows"):
            exe = make_env(self.dir, "e_" + layout, layout)
            self.assertTrue(training.site_packages_dirs(exe),
                            f"{layout} düzeninde site-packages bulunamadı")


class TestHasPackage(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_detects_package_directory(self):
        exe = make_env(self.dir, "withpkg", "posix", packages=("ultralytics",))
        self.assertTrue(training.has_package(exe, "ultralytics"))

    def test_absent_package(self):
        exe = make_env(self.dir, "bare", "posix")
        self.assertFalse(training.has_package(exe, "ultralytics"))

    def test_dist_info_only_counts(self):
        exe = make_env(self.dir, "distonly", "posix")
        site = os.path.join(self.dir, "distonly", "lib", "python3.11",
                            "site-packages")
        os.makedirs(os.path.join(site, "ultralytics-8.3.0.dist-info"))
        self.assertTrue(training.has_package(exe, "ultralytics"))

    def test_missing_interpreter_is_false(self):
        self.assertFalse(training.has_package("", "ultralytics"))
        self.assertFalse(training.has_package("/yok/python", "ultralytics"))

    def test_windows_layout(self):
        exe = make_env(self.dir, "win", "windows", packages=("ultralytics",))
        self.assertTrue(training.has_package(exe, "ultralytics"))

    def test_real_interpreter_sees_a_real_package(self):
        # Kendi yorumlayıcımızda numpy kurulu; tarama onu görmeli
        self.assertTrue(training.has_package(sys.executable, "numpy"))


class TestCandidateDiscovery(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_candidates_are_unique_and_existing(self):
        candidates = training.candidate_pythons("")
        normalized = [os.path.normcase(os.path.realpath(p)) for p in candidates]
        self.assertEqual(len(normalized), len(set(normalized)))
        for path in candidates:
            self.assertTrue(os.path.isfile(path), path)

    def test_running_interpreter_is_a_candidate(self):
        if training.is_frozen():
            self.skipTest("paketlenmiş çalıştırmada base_python() boştur")
        real = os.path.normcase(os.path.realpath(sys.executable))
        found = {os.path.normcase(os.path.realpath(p))
                 for p in training.candidate_pythons("")}
        self.assertIn(real, found)

    def test_project_environment_comes_first(self):
        project = os.path.join(self.dir, "proje")
        layout = "windows" if os.name == "nt" else "posix"
        make_env(project, training.TRAIN_ENV_DIRNAME, layout)
        expected = training.venv_python(
            os.path.join(project, training.TRAIN_ENV_DIRNAME))
        candidates = training.candidate_pythons(project)
        self.assertEqual(os.path.normcase(os.path.realpath(candidates[0])),
                         os.path.normcase(os.path.realpath(expected)))

    def test_discover_reports_what_it_scanned(self):
        found, scanned = training.discover_training_python("")
        self.assertIsInstance(scanned, list)
        if found is None:
            self.assertFalse(any(training.has_package(p) for p in scanned))
        else:
            self.assertTrue(training.has_package(found))

    def test_discover_finds_project_environment(self):
        project = os.path.join(self.dir, "proje")
        layout = "windows" if os.name == "nt" else "posix"
        make_env(project, training.TRAIN_ENV_DIRNAME, layout,
                 packages=("ultralytics",))
        found, _ = training.discover_training_python(project)
        self.assertIsNotNone(found)
        self.assertTrue(training.has_package(found))


class TestCommandBuilders(unittest.TestCase):
    def test_install_command_is_a_list(self):
        command = training.install_package_command(
            "C:\\Program Files\\Python\\python.exe", "ultralytics", "onnx")
        self.assertIsInstance(command, list)
        # Yol TEK bir öğe olmalı: boşluktan bölünürse komut çalışmaz
        self.assertEqual(command[0], "C:\\Program Files\\Python\\python.exe")
        self.assertEqual(command[1:4], ["-m", "pip", "install"])
        self.assertIn("ultralytics", command)

    def test_export_command_passes_path_as_argument(self):
        command = training.export_onnx_command(
            "/usr/bin/python3", "/veri/model dosyasi/best.pt", imgsz=512)
        self.assertIsInstance(command, list)
        self.assertEqual(command[0], "/usr/bin/python3")
        self.assertEqual(command[1], "-c")
        # Ağırlık yolu koda gömülmez, argüman olarak geçer: tırnak sorunu olmaz
        self.assertEqual(command[-1], "/veri/model dosyasi/best.pt")
        self.assertIn("imgsz=512", command[2])

    def test_setup_commands_are_lists(self):
        for _description, command in training.setup_commands("python", "/env"):
            self.assertIsInstance(command, list)
            self.assertTrue(all(isinstance(part, str) for part in command))

    def test_quote_command_quotes_only_when_needed(self):
        self.assertEqual(training.quote_command(["python", "-c", "x"]),
                         "python -c x")
        self.assertEqual(training.quote_command(["C:\\Program Files\\py.exe", "-V"]),
                         '"C:\\Program Files\\py.exe" -V')

    def test_parse_marked_extracts_value(self):
        output = f"gurultu\n{training.MARK_ONNX}/tmp/best.onnx\nbaska satir"
        self.assertEqual(training.parse_marked(output, training.MARK_ONNX),
                         "/tmp/best.onnx")
        self.assertIsNone(training.parse_marked("hicbir sey", training.MARK_ONNX))


class TestModelLibraryImport(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.library = training.ModelLibrary(self.dir)
        self.library.ensure()
        self.source = os.path.join(self.dir, "disarida", "best.pt")
        os.makedirs(os.path.dirname(self.source))
        with open(self.source, "wb") as handle:
            handle.write(b"sahte agirlik")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_import_copies_and_keeps_extension(self):
        target = self.library.import_model(self.source)
        self.assertTrue(os.path.isfile(target))
        self.assertTrue(target.endswith(".pt"))
        self.assertTrue(os.path.isfile(self.source), "orijinal dosya taşınmamalı")

    def test_imported_model_appears_in_library(self):
        target = self.library.import_model(self.source)
        self.assertIn(os.path.abspath(target),
                      [os.path.abspath(p) for p in self.library.list_models()])

    def test_second_import_does_not_overwrite(self):
        first = self.library.import_model(self.source, "aku")
        second = self.library.import_model(self.source, "aku")
        self.assertNotEqual(os.path.abspath(first), os.path.abspath(second))
        self.assertTrue(os.path.isfile(first))
        self.assertTrue(os.path.isfile(second))

    def test_unsupported_extension_rejected(self):
        other = os.path.join(self.dir, "belge.txt")
        with open(other, "w") as handle:
            handle.write("x")
        with self.assertRaises(ValueError):
            self.library.import_model(other)

    def test_missing_source_raises(self):
        with self.assertRaises(FileNotFoundError):
            self.library.import_model(os.path.join(self.dir, "yok.onnx"))


class TestModelFormatHelpers(unittest.TestCase):
    def test_extension_detection(self):
        self.assertTrue(inference.is_weights_file("a/b/best.pt"))
        self.assertTrue(inference.is_weights_file("BEST.PTH"))
        self.assertFalse(inference.is_weights_file("model.onnx"))
        self.assertTrue(inference.is_onnx_file("model.ONNX"))

    def test_sibling_onnx_path(self):
        self.assertEqual(inference.sibling_onnx(os.path.join("m", "best.pt")),
                         os.path.join("m", "best.onnx"))

    def test_load_detector_explains_missing_ultralytics(self):
        """.pt yüklenemiyorsa hata mesajı ne yapılacağını söylemeli."""
        if inference.has_ultralytics():
            self.skipTest("bu ortamda ultralytics kurulu")
        folder = tempfile.mkdtemp()
        try:
            weights = os.path.join(folder, "best.pt")
            with open(weights, "wb") as handle:
                handle.write(b"x")
            with self.assertRaises(RuntimeError) as caught:
                inference.load_detector(weights)
            self.assertIn("ONNX", str(caught.exception))
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_sibling_onnx_is_used_when_ultralytics_absent(self):
        if inference.has_ultralytics():
            self.skipTest("bu ortamda ultralytics kurulu")
        folder = tempfile.mkdtemp()
        try:
            weights = os.path.join(folder, "best.pt")
            onnx = os.path.join(folder, "best.onnx")
            for path in (weights, onnx):
                with open(path, "wb") as handle:
                    handle.write(b"x")
            # Yanındaki .onnx bozuk olduğu için yükleme yine başarısız olur,
            # ama mesaj ARTIK 'ultralytics gerekir' değil: yol seçimi doğru.
            with self.assertRaises(Exception) as caught:
                inference.load_detector(weights)
            self.assertNotIn("ultralytics", str(caught.exception).lower())
        finally:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
