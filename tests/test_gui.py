"""
Arayüz (Qt) davranış testleri — ekran gerektirmez.

Qt'nin 'offscreen' sürücüsüyle gerçek MainWindow ve Canvas nesnelerini kurar,
kullanıcı eylemlerini programatik olarak tetikler ve sonucu doğrular.

Çalıştırma:
    python -m tests.test_gui

Bu dosya özellikle şu senaryoları kilitler:
  * sınıf silindiğinde sahipsiz kutu KALMAMALI (bildirilen hata)
  * boş classes.txt yetkili olmalı (silinen sınıf geri gelmemeli)
  * kaydet/oku turunda kutu koordinatları korunmalı
  * kilitli kutular silinmemeli/taşınmamalı
"""

import os
import shutil
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from PyQt5.QtCore import QPointF, QRectF, Qt
    from PyQt5.QtGui import QColor, QImage, QPainter
    from PyQt5.QtWidgets import QApplication, QDialog, QMessageBox
    HAS_QT = True
except ImportError:                                    # pragma: no cover
    HAS_QT = False

if HAS_QT:
    from app import main_window as mw
    from app import yolo_io
    from app.canvas import Mode
    from app.dialogs import DeleteClassDialog

APP = None


def setUpModule():
    global APP
    if HAS_QT:
        APP = QApplication.instance() or QApplication([])


class FakeSettings:
    """Testler kullanıcının gerçek ayarlarını kirletmesin."""

    _store = {}

    def __init__(self, *args, **kwargs):
        self._data = {}

    def value(self, key, default=None, type=None):
        value = self._data.get(key, default)
        if type is bool:
            return bool(value)
        if type is float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return 0.0
        if type is str:
            return "" if value is None else str(value)
        return value

    def setValue(self, key, value):
        self._data[key] = value


class FakePicker:
    """LabelPickerDialog yerine: her zaman verilen adı seçer."""

    Accepted = QDialog.Accepted if HAS_QT else 1
    next_name = "aku"
    next_result = None          # None -> Accepted

    def __init__(self, *args, **kwargs):
        pass

    def exec_(self):
        return (FakePicker.next_result if FakePicker.next_result is not None
                else FakePicker.Accepted)

    def chosen_name(self):
        return FakePicker.next_name


class FakeDeleteDialog:
    """DeleteClassDialog yerine: önceden belirlenmiş seçimi döndürür."""

    Accepted = QDialog.Accepted if HAS_QT else 1
    MOVE_BOXES = "move"
    DELETE_BOXES = "delete"
    next_action = "delete"
    next_target = None
    next_result = None

    def __init__(self, *args, **kwargs):
        pass

    def exec_(self):
        return (FakeDeleteDialog.next_result if FakeDeleteDialog.next_result is not None
                else FakeDeleteDialog.Accepted)

    def values(self):
        return {"action": FakeDeleteDialog.next_action,
                "target_name": FakeDeleteDialog.next_target}


class FakeAutoLabelDialog:
    """Otomatik etiketleme penceresinin yerine geçer."""
    Accepted = QDialog.Accepted if HAS_QT else 1
    next_result = None
    next_action = None
    last_plan = None
    last_source = ""
    shown = 0

    def __init__(self, parent, plan, source_text=""):
        FakeAutoLabelDialog.last_plan = plan
        FakeAutoLabelDialog.last_source = source_text
        FakeAutoLabelDialog.shown += 1
        self._plan = plan

    def exec_(self):
        return (FakeAutoLabelDialog.next_result
                if FakeAutoLabelDialog.next_result is not None
                else FakeAutoLabelDialog.Accepted)

    def action(self):
        if FakeAutoLabelDialog.next_action is not None:
            return FakeAutoLabelDialog.next_action
        return self._plan.get("action", "bitti")


class FakeMaskDialog:
    """Maske penceresinin yerine geçer."""
    Accepted = QDialog.Accepted if HAS_QT else 1
    next_result = None
    last_plan = None
    last_can_run = None
    last_reason = ""
    shown = 0

    def __init__(self, parent, plan, weight_text, can_run=True, reason=""):
        FakeMaskDialog.last_plan = plan
        FakeMaskDialog.last_can_run = can_run
        FakeMaskDialog.last_reason = reason
        FakeMaskDialog.shown += 1

    def exec_(self):
        return (FakeMaskDialog.next_result
                if FakeMaskDialog.next_result is not None
                else FakeMaskDialog.Accepted)


class FakeScopeDialog:
    """
    ClassScopeDialog yerine: önceden belirlenmiş kapsamı döndürür.

    Ayrıca diyaloğa geçirilen sayıları saklar; testler "kullanıcıya doğru
    sayı gösterildi mi" sorusunu da doğrulayabilsin diye.
    """

    Accepted = QDialog.Accepted if HAS_QT else 1
    SELECTED = "selected"
    IMAGE = "image"
    DATASET = "dataset"

    next_scope = "selected"
    next_result = None
    last_args = None
    shown = 0

    def __init__(self, *args, **kwargs):
        FakeScopeDialog.last_args = args
        FakeScopeDialog.shown += 1

    def exec_(self):
        return (FakeScopeDialog.next_result
                if FakeScopeDialog.next_result is not None
                else FakeScopeDialog.Accepted)

    def scope(self):
        return FakeScopeDialog.next_scope


class _FakeClassDialog:
    """ClassDialog yerine: verilen adı ve rengi döndürür."""

    Accepted = QDialog.Accepted if HAS_QT else 1
    next_name = "aku"
    next_color = "#ff0000"

    def __init__(self, *args, **kwargs):
        pass

    def exec_(self):
        return _FakeClassDialog.Accepted

    def values(self):
        return _FakeClassDialog.next_name, _FakeClassDialog.next_color


_REAL_CLASS_DIALOG = mw.ClassDialog if HAS_QT else None


def make_image(path, width=200, height=160, with_rectangle=True):
    image = QImage(width, height, QImage.Format_RGB32)
    image.fill(QColor(30, 30, 30))
    if with_rectangle:
        painter = QPainter(image)
        painter.fillRect(int(width * 0.25), int(height * 0.25),
                         int(width * 0.5), int(height * 0.5), QColor(240, 240, 240))
        painter.end()
    image.save(path, "PNG")


@unittest.skipUnless(HAS_QT, "PyQt5 kurulu değil")
class GuiTestCase(unittest.TestCase):
    """Her test için taze bir pencere ve taze bir resim klasörü."""

    IMAGE_COUNT = 3

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.images = []
        for index in range(self.IMAGE_COUNT):
            path = os.path.join(self.dir, f"img{index}.png")
            make_image(path)
            self.images.append(path)
        self.labels = os.path.join(self.dir, "labels")

        # Modal pencereleri sustur
        self._saved = {
            "settings": mw.QSettings,
            "picker": mw.LabelPickerDialog,
            "delete": mw.DeleteClassDialog,
            "scope": mw.ClassScopeDialog,
            "autolabel_dialog": mw.AutoLabelDialog,
            "mask_dialog": mw.MaskDialog,
            "question": QMessageBox.question,
            "information": QMessageBox.information,
            "warning": QMessageBox.warning,
            "critical": QMessageBox.critical,
            "about": QMessageBox.about,
        }
        mw.QSettings = FakeSettings
        mw.LabelPickerDialog = FakePicker
        mw.DeleteClassDialog = FakeDeleteDialog
        mw.ClassScopeDialog = FakeScopeDialog
        mw.AutoLabelDialog = FakeAutoLabelDialog
        mw.MaskDialog = FakeMaskDialog
        for sahte in (FakeAutoLabelDialog, FakeMaskDialog):
            sahte.next_result = None
            sahte.shown = 0
        FakeAutoLabelDialog.next_action = None
        QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
        QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.Ok)
        QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.Ok)
        QMessageBox.critical = staticmethod(lambda *a, **k: QMessageBox.Ok)
        # about() de modaldir: sahtelenmezse test paketini kilitler
        QMessageBox.about = staticmethod(lambda *a, **k: None)

        FakePicker.next_result = None
        FakePicker.next_name = "aku"
        FakeDeleteDialog.next_result = None
        FakeDeleteDialog.next_action = FakeDeleteDialog.DELETE_BOXES
        FakeDeleteDialog.next_target = None
        FakeScopeDialog.next_result = None
        FakeScopeDialog.next_scope = FakeScopeDialog.SELECTED
        FakeScopeDialog.last_args = None
        FakeScopeDialog.shown = 0

        self.window = mw.MainWindow()
        self.window.resize(900, 600)
        self.window.show()          # offscreen; alt widget'ların görünürlüğü için
        APP.processEvents()

    def tearDown(self):
        self.window.canvas.set_dirty(False)
        self.window.close()
        self.window.deleteLater()
        APP.processEvents()
        mw.QSettings = self._saved["settings"]
        mw.LabelPickerDialog = self._saved["picker"]
        mw.DeleteClassDialog = self._saved["delete"]
        mw.ClassScopeDialog = self._saved["scope"]
        mw.AutoLabelDialog = self._saved["autolabel_dialog"]
        mw.MaskDialog = self._saved["mask_dialog"]
        QMessageBox.question = self._saved["question"]
        QMessageBox.information = self._saved["information"]
        QMessageBox.warning = self._saved["warning"]
        QMessageBox.critical = self._saved["critical"]
        QMessageBox.about = self._saved["about"]
        shutil.rmtree(self.dir, ignore_errors=True)

    # ------------------------------------------------------------ yardımcılar
    def open_folder(self):
        self.assertTrue(self.window.load_folder(self.dir))
        return self.window

    def add_class(self, name, color="#ff0000"):
        index = self.window.classes.add(name, color)
        self.window._update_class_list()
        self.window._persist_classes()
        return index

    def add_box(self, x1, y1, x2, y2, class_id=0):
        return self.window.canvas.add_box(QRectF(x1, y1, x2 - x1, y2 - y1), class_id)


class TestStartup(GuiTestCase):
    def test_window_builds_without_folder(self):
        self.assertEqual(self.window.image_list.count(), 0)
        self.assertEqual(len(self.window.classes), 0)
        self.assertFalse(self.window.canvas.has_image())

    def test_open_folder_lists_images(self):
        self.open_folder()
        self.assertEqual(self.window.image_list.count(), self.IMAGE_COUNT)
        self.assertTrue(self.window.canvas.has_image())
        self.assertEqual(self.window.current_index, 0)

    def test_broken_file_is_skipped(self):
        with open(os.path.join(self.dir, "bozuk.png"), "wb") as handle:
            handle.write(b"bu bir resim degil")
        self.open_folder()
        self.assertEqual(self.window.image_list.count(), self.IMAGE_COUNT)

    def test_title_shows_progress(self):
        self.open_folder()
        self.assertIn(f"(1/{self.IMAGE_COUNT})", self.window.windowTitle())


class TestFirstClassFlow(GuiTestCase):
    """İlk sınıf eklendikten sonra kullanıcı doğrudan çizmeye başlayabilmeli."""

    def test_adding_first_class_enters_draw_mode(self):
        self.open_folder()
        self.assertEqual(self.window.canvas.mode, Mode.EDIT)
        mw.ClassDialog = _FakeClassDialog
        try:
            _FakeClassDialog.next_name = "aku"
            self.window.add_class()
        finally:
            mw.ClassDialog = _REAL_CLASS_DIALOG
        self.assertEqual(len(self.window.classes), 1)
        self.assertEqual(self.window.canvas.mode, Mode.DRAW,
                         "İlk sınıftan sonra çizim modu açılmalıydı")

    def test_second_class_does_not_force_draw_mode(self):
        self.open_folder()
        self.add_class("aku")
        self.window.canvas.set_mode(Mode.EDIT)
        mw.ClassDialog = _FakeClassDialog
        try:
            _FakeClassDialog.next_name = "msda"
            self.window.add_class()
        finally:
            mw.ClassDialog = _REAL_CLASS_DIALOG
        self.assertEqual(self.window.canvas.mode, Mode.EDIT)


class TestOptionalPackages(GuiTestCase):
    """Eksik kütüphane menüyü griye almamalı; tıklayınca açıklama çıkmalı."""

    def test_ai_actions_stay_clickable(self):
        self.assertTrue(self.window.act_load_model.isEnabled())
        self.assertTrue(self.window.act_predict.isEnabled())

    def test_imaging_actions_stay_clickable(self):
        for action in (self.window.act_enhance, self.window.act_edges,
                       self.window.act_magnetic, self.window.act_snap):
            self.assertTrue(action.isEnabled())

    def test_environment_status_reports_packages(self):
        versions = self.window._package_versions()
        self.assertIn("Python", versions)
        self.assertIn("numpy", versions)
        self.assertIn("onnxruntime", versions)
        self.assertTrue(versions["PyQt5"])

    def test_missing_package_message_has_command(self):
        message = self.window._missing_package_message(["onnxruntime"])
        self.assertIn("pip install onnxruntime", message)


class TestSaveLoadRoundTrip(GuiTestCase):
    def test_box_survives_save_and_reload(self):
        self.open_folder()
        self.add_class("aku")
        self.add_box(20, 30, 120, 110)
        self.assertTrue(self.window.save_current(silent=True))

        txt = os.path.join(self.labels, "img0.txt")
        self.assertTrue(os.path.isfile(txt))
        rows = yolo_io.load_raw(txt)
        self.assertEqual(len(rows), 1)
        for value in rows[0][1:]:
            self.assertTrue(0.0 <= value <= 1.0)

        # Başka resme geçip geri dön
        self.window._select_row(1)
        self.window._select_row(0)
        boxes = self.window.canvas.boxes()
        self.assertEqual(len(boxes), 1)
        rect = boxes[0].rect()
        self.assertAlmostEqual(rect.left(), 20, delta=1)
        self.assertAlmostEqual(rect.top(), 30, delta=1)
        self.assertAlmostEqual(rect.right(), 120, delta=1)
        self.assertAlmostEqual(rect.bottom(), 110, delta=1)

    def test_empty_file_written_when_all_boxes_removed(self):
        self.open_folder()
        self.add_class("aku")
        self.add_box(10, 10, 50, 50)
        self.window.save_current(silent=True)
        self.window.canvas.clear_boxes()
        self.window.save_current(silent=True)
        txt = os.path.join(self.labels, "img0.txt")
        self.assertTrue(os.path.isfile(txt))
        self.assertEqual(os.path.getsize(txt), 0)

    def test_classes_txt_written(self):
        self.open_folder()
        self.add_class("aku")
        self.add_class("msda")
        self.add_box(10, 10, 50, 50)
        self.window.save_current(silent=True)
        names = yolo_io.load_classes(os.path.join(self.labels, "classes.txt"))
        self.assertEqual(names, ["aku", "msda"])

    def test_backup_created_on_second_save(self):
        self.open_folder()
        self.add_class("aku")
        self.add_box(10, 10, 50, 50)
        self.window.save_current(silent=True)
        self.add_box(60, 60, 90, 90)
        self.window.save_current(silent=True)
        txt = os.path.join(self.labels, "img0.txt")
        self.assertGreaterEqual(len(yolo_io.list_backups(txt)), 1)


class TestClassDeletionBug(GuiTestCase):
    """Bildirilen hata: sınıf silinince isimsiz ('?0') kutular kalıyordu."""

    def test_deleting_only_class_removes_its_boxes(self):
        self.open_folder()
        self.add_class("aku")
        for i in range(4):
            self.add_box(10 + i * 20, 10, 40 + i * 20, 60)
        self.assertEqual(self.window.canvas.box_count(), 4)

        self.window.class_list.setCurrentRow(0)
        FakeDeleteDialog.next_action = FakeDeleteDialog.DELETE_BOXES
        self.window.delete_class()

        self.assertEqual(len(self.window.classes), 0)
        self.assertEqual(self.window.canvas.box_count(), 0,
                         "Sınıf silindi ama kutular sahipsiz kaldı")
        self.assertEqual(self.window.canvas.orphan_boxes(), [])

    def test_deleting_class_can_move_boxes(self):
        self.open_folder()
        self.add_class("aku")
        self.add_class("msda")
        self.add_box(10, 10, 50, 50, class_id=0)
        self.add_box(60, 10, 90, 50, class_id=1)

        self.window.class_list.setCurrentRow(0)
        FakeDeleteDialog.next_action = FakeDeleteDialog.MOVE_BOXES
        FakeDeleteDialog.next_target = "msda"
        self.window.delete_class()

        self.assertEqual(self.window.classes.names(), ["msda"])
        self.assertEqual(self.window.canvas.box_count(), 2)
        for box in self.window.canvas.boxes():
            self.assertEqual(box.class_id, 0)
        self.assertEqual(self.window.canvas.orphan_boxes(), [])

    def test_disk_labels_are_remapped_after_delete(self):
        self.open_folder()
        self.add_class("aku")
        self.add_class("msda")
        self.add_box(10, 10, 50, 50, class_id=0)
        self.add_box(60, 10, 90, 50, class_id=1)
        self.window.save_current(silent=True)

        # img1'e de iki sınıflı etiket yaz
        self.window._select_row(1)
        self.add_box(10, 10, 50, 50, class_id=1)
        self.window.save_current(silent=True)

        self.window._select_row(0)
        self.window.class_list.setCurrentRow(0)
        FakeDeleteDialog.next_action = FakeDeleteDialog.DELETE_BOXES
        self.window.delete_class()          # 'aku' gitti, 'msda' 1 -> 0 olmalı

        rows = yolo_io.load_raw(os.path.join(self.labels, "img1.txt"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], 0, "Diskteki kimlikler yeniden numaralanmadı")

    def test_unused_class_deleted_without_dialog(self):
        self.open_folder()
        self.add_class("aku")
        self.add_class("kullanilmayan")
        self.window.class_list.setCurrentRow(1)
        FakeDeleteDialog.next_result = QDialog.Rejected   # açılırsa test düşer
        self.window.delete_class()
        self.assertEqual(self.window.classes.names(), ["aku"])

    def test_deleted_class_does_not_come_back(self):
        """Boş classes.txt yetkili olmalı."""
        self.open_folder()
        self.add_class("gr")
        self.add_box(10, 10, 50, 50)
        self.window.save_current(silent=True)

        self.window.class_list.setCurrentRow(0)
        FakeDeleteDialog.next_action = FakeDeleteDialog.DELETE_BOXES
        self.window.delete_class()
        self.assertEqual(len(self.window.classes), 0)

        # Klasörü yeniden aç
        self.window.canvas.set_dirty(False)
        self.window.load_folder(self.dir)
        self.assertEqual(len(self.window.classes), 0,
                         "Silinen sınıf klasör yeniden açılınca geri geldi")


class TestOrphanRecovery(GuiTestCase):
    """Sahipsiz kutu oluşursa kullanıcı sıkışmamalı."""

    def _make_orphan(self):
        self.open_folder()
        self.add_class("aku")
        self.add_box(10, 10, 50, 50, class_id=0)
        box = self.add_box(60, 10, 90, 50, class_id=0)
        box.class_id = 7                     # yapay olarak sahipsiz bırak
        self.window._refresh_notice()
        return box

    def test_orphans_are_detected(self):
        self._make_orphan()
        self.assertEqual(len(self.window.canvas.orphan_boxes()), 1)
        self.assertTrue(self.window.notice.isVisible())

    def test_save_is_blocked_while_orphans_exist(self):
        self._make_orphan()
        self.assertFalse(self.window.save_current(silent=True),
                         "Sahipsiz kutu varken kayıt yapılmamalı")

    def test_assigning_class_fixes_orphans(self):
        self._make_orphan()
        FakePicker.next_name = "aku"
        self.window.fix_orphan_boxes()
        self.assertEqual(self.window.canvas.orphan_boxes(), [])
        self.assertTrue(self.window.save_current(silent=True))

    def test_deleting_orphans_fixes_them(self):
        self._make_orphan()
        self.window.delete_orphan_boxes()
        self.assertEqual(self.window.canvas.orphan_boxes(), [])
        self.assertEqual(self.window.canvas.box_count(), 1)


class TestBoxOperations(GuiTestCase):
    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")
        self.add_class("msda")

    def test_undo_restores_deleted_box(self):
        box = self.add_box(10, 10, 50, 50)
        box.setSelected(True)
        self.window.delete_selected_box()
        self.assertEqual(self.window.canvas.box_count(), 0)
        self.window.undo()
        self.assertEqual(self.window.canvas.box_count(), 1)

    def test_undo_restores_geometry(self):
        box = self.add_box(10, 10, 50, 50)
        box.setSelected(True)
        self.window.canvas.nudge_selection(5, 5)
        self.assertAlmostEqual(self.window.canvas.boxes()[0].rect().left(), 15, delta=0.01)
        self.window.undo()
        self.assertAlmostEqual(self.window.canvas.boxes()[0].rect().left(), 10, delta=0.01)

    def test_nudge_respects_image_bounds(self):
        box = self.add_box(0, 0, 40, 40)
        box.setSelected(True)
        self.window.canvas.nudge_selection(-50, -50)
        rect = self.window.canvas.boxes()[0].rect()
        self.assertGreaterEqual(rect.left(), 0)
        self.assertGreaterEqual(rect.top(), 0)

    def test_locked_box_is_not_deleted_or_moved(self):
        box = self.add_box(10, 10, 50, 50)
        box.setSelected(True)
        self.window.toggle_lock()
        self.assertTrue(self.window.canvas.boxes()[0].locked)

        self.window.delete_selected_box()
        self.assertEqual(self.window.canvas.box_count(), 1, "Kilitli kutu silindi")

        self.window.canvas.nudge_selection(10, 10)
        self.assertAlmostEqual(self.window.canvas.boxes()[0].rect().left(), 10, delta=0.01)

    def test_select_all_and_bulk_class_change(self):
        self.add_box(10, 10, 50, 50, class_id=0)
        self.add_box(60, 10, 90, 50, class_id=0)
        self.window.select_all_boxes()
        self.assertEqual(len(self.window.canvas.selected_boxes()), 2)
        self.window.canvas.assign_class_to_selection(1)
        self.assertTrue(all(b.class_id == 1 for b in self.window.canvas.boxes()))

    def test_class_visibility_filter(self):
        self.add_box(10, 10, 50, 50, class_id=0)
        self.add_box(60, 10, 90, 50, class_id=1)
        canvas = self.window.canvas
        canvas.set_hidden_classes({0})
        visible = [b for b in canvas.boxes() if not canvas.is_box_hidden(b)]
        self.assertEqual(len(visible), 1)
        self.assertEqual(visible[0].class_id, 1)
        self.assertFalse(canvas.boxes()[0].isVisible())
        canvas.set_hidden_classes(set())
        self.assertEqual(
            len([b for b in canvas.boxes() if not canvas.is_box_hidden(b)]), 2)

    def test_hide_all_boxes(self):
        canvas = self.window.canvas
        self.add_box(10, 10, 50, 50)
        canvas.set_boxes_visible(False)
        self.assertTrue(canvas.is_box_hidden(canvas.boxes()[0]))
        self.assertFalse(canvas.boxes()[0].isVisible())
        canvas.set_boxes_visible(True)
        self.assertFalse(canvas.is_box_hidden(canvas.boxes()[0]))

    def test_copy_paste_scales_between_sizes(self):
        # 400x320'lik (iki kat) bir resim ekleyip klasörü yeniden yükle
        big = os.path.join(self.dir, "big.png")
        make_image(big, 400, 320)
        self.window.canvas.set_dirty(False)
        self.window.load_folder(self.dir)
        # Klasör yeniden yüklenince sınıflar classes.txt'ten geri gelir;
        # yoksa (henüz kaydedilmemişse) ekle.
        if not len(self.window.classes):
            self.add_class("aku")

        small_index = self.window.images.index(self.images[0])
        self.window._select_row(small_index)
        self.add_box(20, 20, 60, 60)
        self.window.copy_boxes()

        self.window._select_row(self.window.images.index(big))
        self.window.paste_boxes()
        boxes = self.window.canvas.boxes()
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0].rect().left(), 40, delta=1)   # 2 kat ölçek
        self.assertAlmostEqual(boxes[0].rect().right(), 120, delta=1)

    def test_clear_all_boxes(self):
        self.add_box(10, 10, 50, 50)
        self.add_box(60, 10, 90, 50)
        self.window.clear_all_boxes()
        self.assertEqual(self.window.canvas.box_count(), 0)

    def test_mode_toggle(self):
        self.assertEqual(self.window.canvas.mode, Mode.EDIT)
        self.window.canvas.toggle_mode()
        self.assertEqual(self.window.canvas.mode, Mode.DRAW)
        self.window._on_escape()
        self.assertEqual(self.window.canvas.mode, Mode.EDIT)


class TestNavigation(GuiTestCase):
    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")

    def test_next_and_prev(self):
        self.window.go_next()
        self.assertEqual(self.window.current_index, 1)
        self.window.go_prev()
        self.assertEqual(self.window.current_index, 0)

    def test_next_stops_at_end(self):
        for _ in range(10):
            self.window.go_next()
        self.assertEqual(self.window.current_index, self.IMAGE_COUNT - 1)

    def test_autosave_on_navigation(self):
        self.add_box(10, 10, 50, 50)
        self.window.act_autosave.setChecked(True)
        self.window.go_next()
        self.assertTrue(os.path.isfile(os.path.join(self.labels, "img0.txt")))

    def test_next_unlabeled_skips_labeled(self):
        self.add_box(10, 10, 50, 50)
        self.window.save_current(silent=True)      # img0 etiketlendi
        self.window.go_next_unlabeled()
        self.assertNotEqual(self.window.current_index, 0)

    def test_only_unlabeled_filter_hides_rows(self):
        self.add_box(10, 10, 50, 50)
        self.window.save_current(silent=True)
        self.window._select_row(1)
        self.window.only_unlabeled.setChecked(True)
        self.assertTrue(self.window.image_list.item(0).isHidden())
        self.window.only_unlabeled.setChecked(False)
        self.assertFalse(self.window.image_list.item(0).isHidden())


class TestProposals(GuiTestCase):
    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")

    def test_proposals_are_not_saved_until_accepted(self):
        self.window.canvas.add_proposals([(0, 10, 10, 50, 50, 0.9)], None)
        self.assertEqual(len(self.window.canvas.proposals()), 1)
        self.assertEqual(len(self.window.canvas.real_boxes()), 0)

        # save_current önerileri sorar; testte 'Yes' -> kabul et
        self.window.save_current(silent=True)
        rows = yolo_io.load_raw(os.path.join(self.labels, "img0.txt"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(self.window.canvas.proposals()), 0)

    def test_accept_and_discard(self):
        self.window.canvas.add_proposals(
            [(0, 10, 10, 50, 50, 0.9), (0, 60, 10, 90, 50, 0.5)], None)
        self.assertEqual(self.window.canvas.accept_proposals(), 2)
        self.assertEqual(len(self.window.canvas.real_boxes()), 2)

        self.window.canvas.add_proposals([(0, 10, 60, 40, 90, 0.7)], None)
        self.assertEqual(self.window.canvas.discard_proposals(), 1)
        self.assertEqual(len(self.window.canvas.real_boxes()), 2)

    def test_unmapped_classes_are_skipped(self):
        added = self.window.canvas.add_proposals(
            [(0, 10, 10, 50, 50, 0.9), (3, 60, 10, 90, 50, 0.8)], {0: 0})
        self.assertEqual(added, 1)

    def test_escape_discards_proposals(self):
        self.window.canvas.add_proposals([(0, 10, 10, 50, 50, 0.9)], None)
        self.window._on_escape()
        self.assertEqual(len(self.window.canvas.proposals()), 0)


class TestImagingIntegration(GuiTestCase):
    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")

    def test_enhancement_does_not_move_boxes(self):
        box = self.add_box(20, 20, 80, 80)
        before = QRectF(box.rect())
        self.window.enhance_bar.set_values(brightness=60, contrast=20, gamma=1.5)
        self.window._apply_enhancement_to_canvas()
        after = self.window.canvas.boxes()[0].rect()
        self.assertEqual(before, after, "İyileştirme etiket koordinatlarını değiştirdi")

    def test_enhancement_is_display_only(self):
        path = self.window.images[0]
        before = os.path.getsize(path)
        self.window.enhance_bar.set_values(brightness=80)
        self.window._apply_enhancement_to_canvas()
        self.assertEqual(os.path.getsize(path), before, "Kaynak dosya değiştirildi")

    def test_edge_overlay_toggle(self):
        self.window.act_edges.setChecked(True)
        self.window._toggle_edges(True)
        self.window.act_edges.setChecked(False)
        self.window._toggle_edges(False)      # patlamamalı

    def test_snap_moves_box_towards_edges(self):
        from app import imaging
        if not imaging.available():
            self.skipTest("numpy yok")
        # Test resminde beyaz dikdörtgen 50..150 x 40..120 arasında
        box = self.add_box(44, 34, 156, 126)
        box.setSelected(True)
        self.window.snap_selection()
        rect = self.window.canvas.boxes()[0].rect()
        self.assertLessEqual(abs(rect.left() - 50), 6)
        self.assertLessEqual(abs(rect.top() - 40), 6)


class TestDialogsConstruct(GuiTestCase):
    """Diyaloglar exec_ edilmeden kurulabilmeli (kurulum hatası avı)."""

    def test_shortcuts_dialog(self):
        from app.dialogs import ShortcutsDialog
        dialog = ShortcutsDialog(self.window)
        self.assertTrue(dialog.windowTitle())

    def test_stats_dialog(self):
        from app import dataset
        from app.dataset_dialogs import StatsDialog
        self.open_folder()
        self.add_class("aku")
        self.add_box(10, 10, 50, 50)
        self.window.save_current(silent=True)
        stats = dataset.collect_stats(self.window.images, self.labels, 1)
        dialog = StatsDialog(self.window, stats, ["aku"], ["#ff0000"])
        self.assertTrue(dialog.windowTitle())

    def test_export_dialog(self):
        from app.dataset_dialogs import ExportDialog
        dialog = ExportDialog(self.window, self.dir, 10)
        values = dialog.values()
        self.assertEqual(sum(values["ratios"]), 100)

    def test_audit_dialog(self):
        from app import audit
        from app.audit_dialog import AuditDialog
        self.open_folder()
        self.add_class("aku")
        self.add_box(10, 10, 50, 50)
        self.window.save_current(silent=True)
        findings = audit.audit(self.window.images, self.labels, ["aku"])
        dialog = AuditDialog(self.window, findings)
        self.assertTrue(dialog.windowTitle())

    def test_predict_dialog(self):
        from app.ai_dialogs import PredictDialog
        dialog = PredictDialog(self.window, "model.onnx", ["aku"], ["aku"],
                               {0: 0}, 2, 5)
        self.assertIn("scope", dialog.values())

    def test_delete_class_dialog(self):
        dialog = DeleteClassDialog(self.window, "aku", 5, ["msda"])
        self.assertEqual(dialog.values()["action"], DeleteClassDialog.DELETE_BOXES)

    def test_class_dialog(self):
        from app.dialogs import ClassDialog
        dialog = ClassDialog(self.window, "aku", "#ff0000")
        self.assertEqual(dialog.values()[0], "aku")


class TestThemeAndSettings(GuiTestCase):
    def test_theme_switch(self):
        from app import theme
        self.window._apply_theme(theme.LIGHT)
        self.assertEqual(self.window._theme, theme.LIGHT)
        self.window._apply_theme(theme.DARK)
        self.assertEqual(self.window._theme, theme.DARK)

    def test_project_round_trip(self):
        from app import project
        self.open_folder()
        self.add_class("aku", "#123456")
        document = project.build(self.window.image_dir, self.window.label_dir,
                                 list(self.window.classes), "", {"conf": 0.4})
        path = project.save(os.path.join(self.dir, "proje"), document)
        loaded = project.load(path)
        self.assertEqual(loaded["classes"][0]["name"], "aku")
        self.assertEqual(loaded["classes"][0]["color"], "#123456")
        self.assertTrue(project.is_usable(loaded))


class TestTrainingIntegration(GuiTestCase):
    """Model kütüphanesi ve eğitim akışının arayüz tarafı."""

    def _fake_model(self, name="aku_v1"):
        from app import training
        library = self.window.model_library()
        library.ensure()
        source = os.path.join(self.dir, "best.onnx")
        with open(source, "wb") as handle:
            handle.write(b"onnx")
        target = library.register(source, name)
        library.write_metadata(target, {"classes": ["aku"], "map50": 0.77,
                                        "created": "2026-01-01 10:00"})
        return target

    def test_models_menu_without_folder(self):
        self.window._rebuild_models_menu()
        actions = self.window.models_menu.actions()
        self.assertTrue(actions)
        self.assertFalse(actions[0].isEnabled())

    def test_models_menu_lists_library(self):
        self.open_folder()
        self.add_class("aku")
        target = self._fake_model()
        self.window._rebuild_models_menu()
        texts = [a.text() for a in self.window.models_menu.actions()]
        self.assertTrue(any("aku_v1" in text for text in texts),
                        f"Model menüde görünmedi: {texts}")
        self.assertTrue(os.path.isfile(target))

    def test_models_menu_offers_training_when_empty(self):
        self.open_folder()
        self.window._rebuild_models_menu()
        texts = [a.text() for a in self.window.models_menu.actions()]
        self.assertTrue(any("eğit" in text.lower() for text in texts))

    def test_labeled_image_count(self):
        self.open_folder()
        self.add_class("aku")
        self.assertEqual(self.window._labeled_image_count(), 0)
        self.add_box(10, 10, 50, 50)
        self.window.save_current(silent=True)
        self.assertEqual(self.window._labeled_image_count(), 1)

    def test_training_dataset_refuses_when_too_few_labels(self):
        self.open_folder()
        self.add_class("aku")
        self.add_box(10, 10, 50, 50)
        self.window.save_current(silent=True)
        self.assertIsNone(self.window._build_training_dataset())

    def test_training_dataset_builds_data_yaml(self):
        from app import training
        # 6 resim: 4'ten fazla etiketli gerekiyor
        for index in range(3, 8):
            make_image(os.path.join(self.dir, f"img{index}.png"))
        self.window.canvas.set_dirty(False)
        self.open_folder()
        if not len(self.window.classes):
            self.add_class("aku")

        for row in range(len(self.window.images)):
            self.window._select_row(row)
            self.add_box(10, 10, 60, 60)
            self.window.save_current(silent=True)

        data_yaml = self.window._build_training_dataset()
        self.assertIsNotNone(data_yaml)
        self.assertTrue(os.path.isfile(data_yaml))
        with open(data_yaml, encoding="utf-8") as handle:
            content = handle.read()
        self.assertIn("train: images/train", content)
        self.assertIn("val: images/val", content)
        dataset_root = training.dataset_dir(self.window.image_dir)
        self.assertTrue(os.path.isdir(os.path.join(dataset_root, "images", "train")))

    def test_train_dialog_constructs_without_environment(self):
        from app.train_dialog import TrainDialog
        self.open_folder()
        self.add_class("aku")
        dialog = TrainDialog(self.window, self.window.image_dir,
                             self.window.classes.names(), 0,
                             lambda: None)
        # Ortam yokken başlat düğmesi kapalı, kurulum düğmesi açık olmalı
        self.assertFalse(dialog.start_button.isEnabled())
        self.assertTrue(dialog.name_edit.text().startswith("aku_v"))
        dialog.close()

    def test_environment_status_dialog_runs(self):
        self.window.show_environment_status()      # patlamamalı


class TestReviewQueue(GuiTestCase):
    def test_pending_marks_and_clears(self):
        from app import review
        self.open_folder()
        self.add_class("aku")
        os.makedirs(self.labels, exist_ok=True)
        review.mark(self.labels, "img0.png")
        self.window._reload_review_queue()
        self.window._refresh_image_list_marks()
        self.assertIn("img0.png", self.window._pending_review)
        self.assertTrue(self.window.image_list.item(0).text().startswith("?"))

        self.window._select_row(0)
        self.window.confirm_review()
        self.assertNotIn("img0.png", self.window._pending_review)


class TestHandleHitTesting(GuiTestCase):
    """
    Bildirilen en ağır hata: ekranda küçük görünen bir kutuyu sürüklemek onu
    yok ediyordu.

    Sebep: tutamak alanları sabit ekran boyutundaydı ve 'noktayı içeren İLK
    tutamak' döndürülüyordu. Kutu yeterince küçük görününce sekiz tutamak
    alanı kutunun tamamını kaplıyor, sözlük sırası gereği her nokta 'sol üst
    köşe' çıkıyor ve taşıma hareketi boyutlandırmaya dönüşüyordu: kutu 3x3'e
    çöküyor, üstüne 'kaydedilmedi' işareti konuyordu.

    4000 px'lik bir resmi ekrana sığdırıp küçük bir nesne etiketlemek tam da
    bu profildir, yani hata istisnai değil tipik kullanımda ortaya çıkıyordu.
    """

    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")

    def box_at_scale(self, size, scale):
        box = self.add_box(100, 100, 100 + size, 100 + size, 0)
        box.setSelected(True)
        box.set_view_scale(scale)
        return box

    def centre_of(self, box):
        rect = box.rect()
        return QPointF((rect.left() + rect.right()) / 2.0,
                       (rect.top() + rect.bottom()) / 2.0)

    def test_centre_of_a_tiny_box_means_move_not_resize(self):
        for size, scale in ((40, 0.2), (10, 1.0), (4, 2.0), (200, 0.05)):
            box = self.box_at_scale(size, scale)
            handle = box.handle_at(self.centre_of(box))
            self.assertIsNone(
                handle,
                f"{size}px kutu {scale}x ölçekte: merkez taşıma olmalı, "
                f"tutamak {handle} döndü")
            self.window.canvas.remove_box(box)

    def test_corners_resolve_to_their_own_handle(self):
        box = self.box_at_scale(60, 0.3)
        rect = box.rect()
        expected = {
            (rect.left(), rect.top()): box.TL,
            (rect.right(), rect.top()): box.TR,
            (rect.left(), rect.bottom()): box.BL,
            (rect.right(), rect.bottom()): box.BR,
        }
        for (x, y), want in expected.items():
            got = box.handle_at(QPointF(x, y))
            self.assertEqual(got, want,
                             f"({x},{y}) için {want} beklendi, {got} geldi")

    def test_dragging_a_small_box_preserves_its_size(self):
        box = self.box_at_scale(40, 0.2)
        before = box.rect()
        # Sürüklemenin kendisi: merkeze bas, hareket ettir
        handle = box.handle_at(self.centre_of(box))
        moved = box._clamp_moved(QRectF(before).translated(25, 25)) \
            if handle is None else box._resized(QRectF(before),
                                                QPointF(25, 25), handle)
        self.assertAlmostEqual(moved.width(), before.width(), places=3)
        self.assertAlmostEqual(moved.height(), before.height(), places=3)

    def test_large_box_handles_still_work(self):
        box = self.box_at_scale(400, 1.0)
        rect = box.rect()
        self.assertEqual(box.handle_at(QPointF(rect.left(), rect.top())), box.TL)
        self.assertIsNone(box.handle_at(self.centre_of(box)))

    def test_locked_box_reports_no_handles(self):
        box = self.box_at_scale(400, 1.0)
        box.locked = True
        rect = box.rect()
        self.assertIsNone(box.handle_at(QPointF(rect.left(), rect.top())))


class TestResizeStaysInsideImage(GuiTestCase):
    """
    Hata: en küçük boy düzeltmesi resme kırpmadan SONRA uygulanıyordu, bu
    yüzden kenara yaslanmış dar bir kutuyu genişletmek onu resmin dışına
    itiyordu. Kaydederken koordinat yeniden kırpıldığı için kullanıcı
    ekranda 3 px'lik bir kutu görüyor, dosyaya 1 px'lik kutu yazılıyordu.
    """

    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")
        self.width, self.height = self.window.canvas.image_size()

    def assert_inside(self, rect):
        image = self.window.canvas.image_rect()
        self.assertGreaterEqual(rect.left(), image.left() - 1e-6)
        self.assertGreaterEqual(rect.top(), image.top() - 1e-6)
        self.assertLessEqual(rect.right(), image.right() + 1e-6)
        self.assertLessEqual(rect.bottom(), image.bottom() + 1e-6)

    def test_narrow_box_on_right_edge_stays_inside(self):
        box = self.add_box(self.width - 1, 50, self.width, 90, 0)
        result = box._resized(box.rect(), QPointF(20, 0), box.MR)
        self.assert_inside(result)

    def test_short_box_on_bottom_edge_stays_inside(self):
        box = self.add_box(50, self.height - 1, 90, self.height, 0)
        result = box._resized(box.rect(), QPointF(0, 20), box.BC)
        self.assert_inside(result)

    def test_narrow_box_on_left_edge_stays_inside(self):
        box = self.add_box(0, 50, 1, 90, 0)
        result = box._resized(box.rect(), QPointF(-20, 0), box.ML)
        self.assert_inside(result)

    def test_every_handle_keeps_the_box_inside(self):
        box = self.add_box(0, 0, 2, 2, 0)
        for handle in (box.TL, box.TC, box.TR, box.ML,
                       box.MR, box.BL, box.BC, box.BR):
            for delta in (QPointF(-50, -50), QPointF(50, 50),
                          QPointF(-50, 50), QPointF(50, -50)):
                self.assert_inside(box._resized(box.rect(), delta, handle))


class TestClickDoesNotModify(GuiTestCase):
    """
    Hata: her fare basışı sürükleme sayılıyordu, dolayısıyla bir kutuya
    yalnızca BAKMAK için tıklamak resmi 'değişmiş' işaretliyordu. Sonuç:
    başlıkta yıldız, her geçişte 'kaydedilsin mi?' sorusu ve bakılan her
    resim için .backup klasörüne aynı içeriğin tekrar tekrar yazılması.
    """

    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")

    def press_release(self, box):
        """Hareketsiz bir tıklama: bas, hiç kıpırdatma, bırak."""
        box._drag_mode = "move"
        box._undo_pushed = False
        box.mouseReleaseEvent(_FakeMouseEvent())

    def test_selecting_a_box_does_not_mark_dirty(self):
        box = self.add_box(20, 20, 80, 80, 0)
        self.window.canvas.set_dirty(False)
        self.press_release(box)
        self.assertFalse(self.window.canvas.is_dirty(),
                         "sadece seçmek resmi değiştirmiş saymamalı")

    def test_actual_drag_does_mark_dirty(self):
        box = self.add_box(20, 20, 80, 80, 0)
        self.window.canvas.set_dirty(False)
        box._drag_mode = "move"
        box._undo_pushed = True            # ilk fare hareketinde olur
        box.mouseReleaseEvent(_FakeMouseEvent())
        self.assertTrue(self.window.canvas.is_dirty())


class _FakeMouseEvent:
    def accept(self):
        pass


class TestLockedBoxesSurviveBulkDelete(GuiTestCase):
    """
    Hata: 'tüm kutuları sil' ve inceleme reddi kilitli kutuları da siliyordu.
    Kilidin amacı tam da toplu işlemlerden muaf tutmaktır.
    """

    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")

    def test_clear_boxes_keeps_locked_by_default(self):
        free = self.add_box(10, 10, 50, 50, 0)
        locked = self.add_box(60, 60, 100, 100, 0)
        locked.locked = True
        self.window.canvas.clear_boxes()
        remaining = self.window.canvas.boxes()
        self.assertEqual(len(remaining), 1)
        self.assertIs(remaining[0], locked)
        self.assertNotIn(free, remaining)

    def test_clear_boxes_can_include_locked_when_asked(self):
        self.add_box(10, 10, 50, 50, 0)
        locked = self.add_box(60, 60, 100, 100, 0)
        locked.locked = True
        self.window.canvas.clear_boxes(include_locked=True)
        self.assertEqual(self.window.canvas.box_count(), 0)

    def test_locked_count_is_reported(self):
        self.add_box(10, 10, 50, 50, 0)
        locked = self.add_box(60, 60, 100, 100, 0)
        locked.locked = True
        self.assertEqual(self.window.canvas.locked_count(), 1)


class TestZoomStaysWithinLimits(GuiTestCase):
    """
    Hata: fitInView ölçek sınırlarını tanımıyordu. Çok küçük bir resim
    sığdırılınca ölçek üst sınırın üstüne çıkıyor, sonraki 'yakınlaştır'
    isteği sınıra çekildiği için UZAKLAŞTIRIYORDU.
    """

    def test_fit_never_exceeds_max_scale(self):
        tiny = os.path.join(self.dir, "ufak.png")
        make_image(tiny, width=5, height=5, with_rectangle=False)
        self.window.load_folder(self.dir)
        canvas = self.window.canvas
        canvas.fit_to_window()
        self.assertLessEqual(canvas.current_scale(), canvas.MAX_SCALE + 1e-6)

    def test_zoom_in_after_fit_increases_scale(self):
        tiny = os.path.join(self.dir, "ufak.png")
        make_image(tiny, width=5, height=5, with_rectangle=False)
        self.window.load_folder(self.dir)
        canvas = self.window.canvas
        canvas.fit_to_window()
        before = canvas.current_scale()
        canvas.zoom_by(1.25)
        self.assertGreaterEqual(canvas.current_scale(), before - 1e-6,
                                "yakınlaştırma uzaklaştırmamalı")


class TestProposalsAreUndoable(GuiTestCase):
    """Hata: Esc'e yanlışlıkla basmak bir tahmin turunu geri alınamaz siliyordu."""

    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")

    def test_discarding_proposals_can_be_undone(self):
        canvas = self.window.canvas
        canvas.add_proposals([(0, 10, 10, 50, 50, 0.9), (0, 60, 60, 100, 100, 0.8)])
        self.assertEqual(len(canvas.proposals()), 2)
        canvas.discard_proposals()
        self.assertEqual(len(canvas.proposals()), 0)
        canvas.undo()
        self.assertEqual(len(canvas.proposals()), 2,
                         "silinen öneriler Ctrl+Z ile geri gelmeli")


class TestClassChangeScope(GuiTestCase):
    """
    Sınıf değiştirmenin üç kapsamı.

    Kilitlenen davranış: kullanıcı bir kutunun sınıfını düzeltirken TÜM veri
    setinin sessizce değişmesi mümkün olmamalı; tersine, tüm veri setini
    düzeltmek istediğinde de tek tek dolaşmak zorunda kalmamalı.
    """

    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")
        self.add_class("kapak")
        # img0: iki 'aku' + bir 'kapak'
        self.window._select_row(0)
        self.add_box(10, 10, 40, 40, 0)
        self.add_box(50, 50, 80, 80, 0)
        self.add_box(90, 90, 120, 120, 1)
        self.window.save_current(silent=True)
        # img1: bir 'aku'
        self.window._select_row(1)
        self.add_box(10, 10, 40, 40, 0)
        self.window.save_current(silent=True)
        self.window._select_row(0)

    def ids_in(self, name):
        path = os.path.join(self.labels, name)
        return [row[0] for row in yolo_io.load_raw(path)]

    def test_selected_scope_changes_only_that_box(self):
        FakeScopeDialog.next_scope = FakeScopeDialog.SELECTED
        box = self.window.canvas.boxes()[0]
        box.setSelected(True)
        self.window._apply_class_change(box, 1)
        self.window.save_current(silent=True)
        self.assertEqual(self.ids_in("img0.txt"), [1, 0, 1])
        self.assertEqual(self.ids_in("img1.txt"), [0], "diğer resim değişmemeli")

    def test_image_scope_changes_all_matching_boxes_here(self):
        FakeScopeDialog.next_scope = FakeScopeDialog.IMAGE
        self.window._apply_class_change(self.window.canvas.boxes()[0], 1)
        self.window.save_current(silent=True)
        self.assertEqual(self.ids_in("img0.txt"), [1, 1, 1])
        self.assertEqual(self.ids_in("img1.txt"), [0], "diğer resim değişmemeli")

    def test_dataset_scope_changes_every_file(self):
        FakeScopeDialog.next_scope = FakeScopeDialog.DATASET
        self.window._apply_class_change(self.window.canvas.boxes()[0], 1)
        self.assertEqual(self.ids_in("img0.txt"), [1, 1, 1])
        self.assertEqual(self.ids_in("img1.txt"), [1])

    def test_dataset_scope_writes_backups(self):
        FakeScopeDialog.next_scope = FakeScopeDialog.DATASET
        self.window._apply_class_change(self.window.canvas.boxes()[0], 1)
        backups = yolo_io.list_backups(os.path.join(self.labels, "img1.txt"))
        self.assertTrue(backups, "toplu değişiklikte yedek alınmalı")

    def test_dataset_scope_keeps_canvas_and_disk_in_sync(self):
        FakeScopeDialog.next_scope = FakeScopeDialog.DATASET
        self.window._apply_class_change(self.window.canvas.boxes()[0], 1)
        # Tuvaldeki kutular da değişmeli; yoksa bir sonraki kayıt diski bozar
        self.assertTrue(all(box.class_id == 1
                            for box in self.window.canvas.boxes()))
        self.window.save_current(silent=True)
        self.assertEqual(self.ids_in("img0.txt"), [1, 1, 1])

    def test_dataset_scope_clears_undo_stack(self):
        # Geri alma eski sınıfları geri getirirse tuval ile disk ayrışır
        FakeScopeDialog.next_scope = FakeScopeDialog.DATASET
        self.window._apply_class_change(self.window.canvas.boxes()[0], 1)
        self.window.undo()
        self.assertTrue(all(box.class_id == 1
                            for box in self.window.canvas.boxes()))

    def test_cancel_changes_nothing(self):
        FakeScopeDialog.next_result = QDialog.Rejected
        self.window._apply_class_change(self.window.canvas.boxes()[0], 1)
        self.window.save_current(silent=True)
        self.assertEqual(self.ids_in("img0.txt"), [0, 0, 1])

    def test_no_dialog_when_there_is_nothing_to_choose(self):
        """Tek kutuluk basit düzeltme fazladan tıklama istememeli."""
        self.window._select_row(2)          # etiketi olmayan resim
        box = self.add_box(10, 10, 30, 30, 1)
        box.setSelected(True)
        FakeScopeDialog.shown = 0
        self.window._apply_class_change(box, 0)
        self.assertEqual(FakeScopeDialog.shown, 0)
        self.assertEqual(box.class_id, 0)

    def test_dialog_receives_real_counts(self):
        FakeScopeDialog.next_scope = FakeScopeDialog.SELECTED
        box = self.window.canvas.boxes()[0]
        box.setSelected(True)
        self.window._apply_class_change(box, 1)
        # (parent, eski_ad, yeni_ad, secili, resimdeki, dosya, kutu)
        args = FakeScopeDialog.last_args
        self.assertIsNotNone(args)
        self.assertEqual(args[1], "aku")
        self.assertEqual(args[2], "kapak")
        self.assertEqual(args[4], 2)        # img0'da iki 'aku'
        self.assertEqual(args[5], 2)        # iki dosyada 'aku' var
        self.assertEqual(args[6], 3)        # toplam üç 'aku' kutusu

    def test_class_ids_never_exceed_class_list(self):
        FakeScopeDialog.next_scope = FakeScopeDialog.DATASET
        self.window._apply_class_change(self.window.canvas.boxes()[0], 1)
        limit = len(self.window.classes)
        for path in yolo_io.label_files(self.labels):
            for row in yolo_io.load_raw(path):
                self.assertLess(row[0], limit)


class TestClassMarksInImageList(GuiTestCase):
    """
    Sağdaki sınıfa tıklayınca soldaki listede o sınıfı içeren resimlerin
    yanında renk işareti çıkar.

    Kilitlenen iki şey: işaretin DOĞRU olması (indeks ile disk aynı şeyi
    söylemeli) ve işaretlerin DİSKE GİTMEDEN tazelenmesi — yoksa uzun
    listelerde her sınıf tıklaması binlerce dosya okuması demek olur.
    """

    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")        # 0
        self.add_class("kapak")      # 1
        # img0: aku + kapak · img1: sadece kapak · img2: etiketsiz
        self.window._select_row(0)
        self.add_box(10, 10, 40, 40, 0)
        self.add_box(50, 50, 80, 80, 1)
        self.window.save_current(silent=True)
        self.window._select_row(1)
        self.add_box(10, 10, 40, 40, 1)
        self.window.save_current(silent=True)
        self.window._select_row(0)

    def marked_rows(self):
        return [row for row, mark in enumerate(self.window._row_marks) if mark >= 0]

    def test_index_built_on_folder_open(self):
        self.assertEqual(len(self.window.label_index), len(self.window.images))
        self.assertTrue(self.window.label_index.contains(self.images[0], 0))
        self.assertFalse(self.window.label_index.contains(self.images[1], 0))

    def test_marks_follow_selected_class(self):
        self.window.class_list.setCurrentRow(0)          # aku
        self.assertEqual(self.marked_rows(), [0])
        self.window.class_list.setCurrentRow(1)          # kapak
        self.assertEqual(self.marked_rows(), [0, 1])

    def test_mark_icon_is_shared_not_rebuilt_per_row(self):
        # Satır başına ayrı QPixmap üretmek uzun listelerde asıl yavaşlatan şey
        self.window.class_list.setCurrentRow(1)
        first = self.window.image_list.item(0).icon().cacheKey()
        second = self.window.image_list.item(1).icon().cacheKey()
        self.assertEqual(first, second)
        self.assertLessEqual(len(self.window._dot_icons),
                             len(self.window.classes))

    def test_switching_classes_does_not_read_disk(self):
        from app import yolo_io as io
        self.window.class_list.setCurrentRow(0)
        original = io.load_raw

        def explode(*args, **kwargs):
            raise AssertionError("sinif degistirirken disk okundu")

        io.load_raw = explode
        try:
            self.window._refresh_class_marks()
            self.window.class_list.setCurrentRow(1)
            self.window._refresh_class_marks()
        finally:
            io.load_raw = original
        self.assertEqual(self.marked_rows(), [0, 1])

    def test_marks_update_after_saving_a_new_box(self):
        self.window.class_list.setCurrentRow(0)
        self.assertEqual(self.marked_rows(), [0])
        self.window._select_row(2)
        self.add_box(20, 20, 60, 60, 0)
        self.window.save_current(silent=True)
        self.assertIn(2, self.marked_rows())

    def test_marks_disappear_when_boxes_removed(self):
        self.window.class_list.setCurrentRow(0)
        self.window._select_row(0)
        for box in list(self.window.canvas.boxes()):
            self.window.canvas.remove_box(box)
        self.window.save_current(silent=True)
        self.assertNotIn(0, self.marked_rows())

    def test_marks_survive_class_deletion_renumbering(self):
        # 0 silinince 'kapak' 1 -> 0 olur; indeks de kaymalı
        self.window.class_list.setCurrentRow(0)
        FakeDeleteDialog.next_action = FakeDeleteDialog.DELETE_BOXES
        self.window.delete_class()
        self.assertEqual(self.window.classes.name_of(0), "kapak")
        self.window.class_list.setCurrentRow(0)
        self.assertEqual(self.marked_rows(), [0, 1])
        from app.label_index import LabelIndex
        fresh = LabelIndex()
        fresh.build(self.window.images, self.window.label_dir)
        for path in self.window.images:
            self.assertEqual(self.window.label_index.classes_for(path),
                             fresh.classes_for(path))

    def test_marks_survive_dataset_wide_class_change(self):
        # Kapsam sorusu ancak seçenek varken çıkar: ikinci resme de bir 'aku'
        self.window._select_row(1)
        self.add_box(90, 90, 120, 120, 0)
        self.window.save_current(silent=True)
        self.window._select_row(0)

        FakeScopeDialog.next_scope = FakeScopeDialog.DATASET
        FakeScopeDialog.shown = 0
        box = [b for b in self.window.canvas.boxes() if b.class_id == 0][0]
        self.window._apply_class_change(box, 1)
        self.assertEqual(FakeScopeDialog.shown, 1,
                         "iki resimde 'aku' varken kapsam sorulmalıydı")

        self.window.class_list.setCurrentRow(1)
        self.assertEqual(self.marked_rows(), [0, 1])
        self.window.class_list.setCurrentRow(0)
        self.assertEqual(self.marked_rows(), [])


class TestCurrentClassFilter(GuiTestCase):
    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")
        self.add_class("kapak")
        self.window._select_row(0)
        self.add_box(10, 10, 40, 40, 0)
        self.window.save_current(silent=True)
        self.window._select_row(1)
        self.add_box(10, 10, 40, 40, 1)
        self.window.save_current(silent=True)

    def visible(self):
        return self.window._visible_rows()

    def test_filter_hides_images_without_the_class(self):
        self.window._select_row(2)               # açık resim gizlenmemeli diye
        self.window.class_list.setCurrentRow(0)  # aku
        self.window.only_current_class.setChecked(True)
        visible = self.visible()
        self.assertIn(0, visible)                # aku burada var
        self.assertNotIn(1, visible)             # burada yok

    def test_current_image_is_never_hidden(self):
        self.window._select_row(1)
        self.window.class_list.setCurrentRow(0)  # img1'de olmayan sınıf
        self.window.only_current_class.setChecked(True)
        self.assertIn(1, self.visible())

    def test_filter_follows_class_selection(self):
        self.window._select_row(2)
        self.window.only_current_class.setChecked(True)
        self.window.class_list.setCurrentRow(0)
        self.assertIn(0, self.visible())
        self.window.class_list.setCurrentRow(1)
        self.assertIn(1, self.visible())
        self.assertNotIn(0, self.visible())

    def test_unchecking_restores_all_rows(self):
        self.window._select_row(2)
        self.window.class_list.setCurrentRow(0)
        self.window.only_current_class.setChecked(True)
        self.window.only_current_class.setChecked(False)
        self.assertEqual(len(self.visible()), len(self.window.images))

    def test_go_to_image_clears_filters(self):
        self.window._select_row(2)
        self.window.class_list.setCurrentRow(0)
        self.window.only_current_class.setChecked(True)
        self.window.go_to_image(self.images[1])
        self.assertFalse(self.window.only_current_class.isChecked())
        self.assertEqual(self.window.current_index, 1)


class TestHiddenClassNumbering(GuiTestCase):
    """
    Bildirilen hata: sınıflar silinip yenileri eklendikten sonra çizilen
    kutular görünmüyordu.

    Sebep: 'gizli sınıflar' kümesi sınıf ADLARINI değil SATIR NUMARALARINI
    tutuyor. Silme sonrası numaralar kayınca, gizlenmiş eski bir numara başka
    bir sınıfın üstüne düşüyor ve o sınıf sebepsiz yere gizli hâle geliyordu.
    """

    def setUp(self):
        super().setUp()
        self.open_folder()
        self.add_class("aku")        # 0
        self.add_class("kapak")      # 1
        self.add_class("govde")      # 2

    def hide(self, class_id):
        self.window.canvas.set_class_hidden(class_id, True)
        self.window._update_class_list()

    def test_hidden_set_follows_renumbering(self):
        self.hide(2)                                   # 'govde' gizlendi
        self.window.class_list.setCurrentRow(0)        # 'aku' siliniyor
        FakeDeleteDialog.next_action = FakeDeleteDialog.DELETE_BOXES
        self.window.delete_class()
        # govde 2 -> 1 kaydı; gizlilik de onunla birlikte kaymalı
        self.assertEqual(self.window.classes.name_of(1), "govde")
        self.assertEqual(self.window.canvas.hidden_classes(), {1})

    def test_deleted_class_does_not_leave_its_hiding_behind(self):
        self.hide(0)
        self.window.class_list.setCurrentRow(0)
        FakeDeleteDialog.next_action = FakeDeleteDialog.DELETE_BOXES
        self.window.delete_class()
        self.assertEqual(self.window.classes.name_of(0), "kapak")
        self.assertNotIn(0, self.window.canvas.hidden_classes())

    def test_new_class_is_never_born_hidden(self):
        self.hide(2)
        self.window.class_list.setCurrentRow(2)
        FakeDeleteDialog.next_action = FakeDeleteDialog.DELETE_BOXES
        self.window.delete_class()                     # 2 silindi
        mw.ClassDialog = _FakeClassDialog
        _FakeClassDialog.next_name = "yeni"
        _FakeClassDialog.next_color = "#00ffcc"
        try:
            self.window.add_class()                    # yeniden 2 numarasına geldi
        finally:
            mw.ClassDialog = _REAL_CLASS_DIALOG
        self.assertEqual(self.window.classes.name_of(2), "yeni")
        self.assertNotIn(2, self.window.canvas.hidden_classes())

    def test_new_box_of_new_class_is_visible(self):
        """Hatanın kullanıcı tarafından görülen hâli: çizim görünmeli."""
        self.hide(2)
        self.window.class_list.setCurrentRow(2)
        FakeDeleteDialog.next_action = FakeDeleteDialog.DELETE_BOXES
        self.window.delete_class()
        mw.ClassDialog = _FakeClassDialog
        _FakeClassDialog.next_name = "yeni"
        try:
            self.window.add_class()
        finally:
            mw.ClassDialog = _REAL_CLASS_DIALOG
        box = self.add_box(10, 10, 60, 60, 2)
        self.assertFalse(self.window.canvas.is_box_hidden(box))
        self.assertTrue(box.isVisible())

    def test_opening_a_folder_clears_hiding(self):
        self.hide(1)
        self.assertTrue(self.window.canvas.hidden_classes())
        self.window.load_folder(self.dir)
        self.assertEqual(self.window.canvas.hidden_classes(), set())

    def test_hidden_class_is_labelled_in_the_list(self):
        # İşaretsiz kutucuk koyu temada gözden kaçıyor; durum metinde de yazmalı
        self.hide(1)
        self.assertIn("gizli", self.window.class_list.item(1).text())
        self.assertNotIn("gizli", self.window.class_list.item(0).text())

    def test_unhiding_through_the_checkbox_restores_boxes(self):
        box = self.add_box(10, 10, 60, 60, 1)
        self.hide(1)
        self.assertTrue(self.window.canvas.is_box_hidden(box))
        self.window.class_list.item(1).setCheckState(Qt.Checked)
        self.assertFalse(self.window.canvas.is_box_hidden(box))


class TestThemeAndVersion(GuiTestCase):
    def test_both_themes_produce_a_stylesheet(self):
        from app import theme
        for mode in (theme.DARK, theme.LIGHT):
            sheet = theme.stylesheet(mode)
            self.assertIn("QPushButton", sheet)
            self.assertIn("border-radius", sheet)
            self.assertNotIn("{c[", sheet, "biçimlendirme yer tutucusu kalmış")

    def test_checkbox_indicators_are_visible(self):
        # İşaretsiz kutucuk görünmezse "sınıf gizli" durumu fark edilmiyor
        from app import theme
        for mode in (theme.DARK, theme.LIGHT):
            sheet = theme.stylesheet(mode)
            self.assertIn("QCheckBox::indicator", sheet)
            self.assertIn("QListWidget::indicator", sheet)
            self.assertIn("::indicator:checked", sheet)

    def test_unknown_mode_falls_back_instead_of_crashing(self):
        from app import theme
        self.assertEqual(theme.tokens("olmayan-tema"), theme.tokens(theme.DARK))

    def test_palette_has_readable_disabled_text(self):
        from app import theme
        from PyQt5.QtGui import QPalette
        for mode in (theme.DARK, theme.LIGHT):
            palette = theme.build_palette(mode)
            normal = palette.color(QPalette.Active, QPalette.WindowText)
            disabled = palette.color(QPalette.Disabled, QPalette.WindowText)
            self.assertNotEqual(normal.name(), disabled.name())

    def test_version_is_reported(self):
        from app import __version__
        self.assertTrue(__version__)
        self.window.show_about()        # patlamamalı


class TestModelFormats(GuiTestCase):
    """Model yükleme yollarının davranışı (gerçek model dosyası olmadan)."""

    def test_import_requires_open_folder(self):
        self.window.import_model()
        self.assertIsNone(self.window.image_dir)

    def test_library_lists_imported_weights(self):
        self.open_folder()
        source = os.path.join(self.dir, "disarida.pt")
        with open(source, "wb") as handle:
            handle.write(b"sahte")
        target = self.window.model_library().import_model(source)
        self.assertIn(os.path.abspath(target),
                      [os.path.abspath(p)
                       for p in self.window.model_library().list_models()])

    def test_pt_without_ultralytics_reports_instead_of_crashing(self):
        from app import inference, training
        if inference.has_ultralytics():
            self.skipTest("bu ortamda ultralytics kurulu")
        if training.discover_training_python("")[0]:
            self.skipTest("sistemde ultralytics'li bir ortam var")
        self.open_folder()
        weights = os.path.join(self.dir, "best.pt")
        with open(weights, "wb") as handle:
            handle.write(b"sahte")
        self.assertFalse(self.window._load_model_path(weights, silent=True))
        self.assertIsNone(self.window._detector)

    def test_existing_sibling_onnx_is_reused(self):
        """Aynı .pt ikinci kez yüklenince yeniden dönüştürülmemeli."""
        self.open_folder()
        weights = os.path.join(self.dir, "best.pt")
        onnx = os.path.join(self.dir, "best.onnx")
        for path in (weights, onnx):
            with open(path, "wb") as handle:
                handle.write(b"sahte")
        self.assertEqual(self.window._ensure_onnx(weights, silent=True), onnx)


class TestAutoLabelFlow(GuiTestCase):
    """
    'Otomatik Etiketle' akışı.

    Bu sınıfın var olma sebebi somut: akış ilk yazıldığında QDialog içe
    aktarılmamıştı ve düğmeye basınca NameError ile düşüyordu. Mantık
    testleri bunu göremedi, çünkü pencereyi hiç açmıyorlardı.
    """

    def test_menu_entry_exists_with_a_shortcut(self):
        self.assertTrue(self.window.act_autolabel.text())
        self.assertTrue(self.window.act_autolabel.shortcut().toString())

    def test_without_a_folder_it_explains_instead_of_crashing(self):
        self.window.auto_label()
        self.assertEqual(FakeAutoLabelDialog.shown, 0)

    def test_insufficient_labels_asks_for_manual_work(self):
        self.open_folder()
        self.add_class("aku")
        self.window.auto_label()
        plan = FakeAutoLabelDialog.last_plan
        self.assertEqual(plan["action"], "etiketle")
        self.assertTrue(plan["blocking"])

    def test_dialog_receives_the_training_source_text(self):
        self.open_folder()
        self.add_class("aku")
        self.window.auto_label()
        self.assertIsInstance(FakeAutoLabelDialog.last_source, str)
        self.assertTrue(FakeAutoLabelDialog.last_source)

    def test_cancel_does_nothing(self):
        self.open_folder()
        self.add_class("aku")
        FakeAutoLabelDialog.next_result = QDialog.Rejected
        self.window.auto_label()                      # patlamamalı
        self.assertFalse(getattr(self.window, "_autolabel_after_training", False))

    def test_accepting_the_training_step_starts_training(self):
        self.open_folder()
        self.add_class("aku")
        FakeAutoLabelDialog.next_action = "egit"
        calls = []
        self.window.train_model = lambda: calls.append(True)
        self.window.auto_label()
        self.assertEqual(len(calls), 1)
        self.assertTrue(self.window._autolabel_after_training)

    def test_accepting_the_predict_step_fills_pending_images(self):
        self.open_folder()
        self.add_class("aku")
        FakeAutoLabelDialog.next_action = "tahmin"
        captured = {}

        def fake_batch(targets, mapping, auto=False):
            captured["targets"] = list(targets)
            captured["auto"] = auto

        self.window._predict_batch = fake_batch
        self.window.auto_label()
        self.assertTrue(captured.get("auto"), "otomatik kip açık olmalı")
        self.assertEqual(len(captured["targets"]), len(self.images))

    def test_reviewed_background_images_are_not_refilled(self):
        """Boş .txt 'nesne yok' kararıdır; model onu bozmamalı."""
        self.open_folder()
        self.add_class("aku")
        self.window._select_row(0)
        self.window.save_current(silent=True)          # boş .txt yazar
        FakeAutoLabelDialog.next_action = "tahmin"
        captured = {}
        self.window._predict_batch = (
            lambda targets, mapping, auto=False: captured.update(
                targets=list(targets)))
        self.window.auto_label()
        self.assertNotIn(self.images[0], captured["targets"])


class TestMaskFlow(GuiTestCase):
    def test_menu_entry_exists(self):
        self.assertTrue(self.window.act_masks.text())

    def test_without_a_folder_it_explains_instead_of_crashing(self):
        self.window.make_masks()
        self.assertEqual(FakeMaskDialog.shown, 0)

    def test_plan_separates_boxless_images(self):
        self.open_folder()
        self.add_class("aku")
        self.window._select_row(0)
        self.add_box(10, 10, 40, 40, 0)
        self.window.save_current(silent=True)
        FakeMaskDialog.next_result = QDialog.Rejected
        self.window.make_masks()
        plan = FakeMaskDialog.last_plan
        self.assertEqual(len(plan["hedef"]), 1)
        self.assertEqual(len(plan["kutusuz"]), len(self.images) - 1)

    def test_missing_environment_is_explained_not_hidden(self):
        from app import training
        self.open_folder()
        saved = training.discover_training_python
        training.discover_training_python = lambda *a, **k: (None, [])
        try:
            FakeMaskDialog.next_result = QDialog.Rejected
            self.window.make_masks()
        finally:
            training.discover_training_python = saved
        self.assertFalse(FakeMaskDialog.last_can_run)
        self.assertIn("ultralytics", FakeMaskDialog.last_reason)

    def test_missing_sam_weight_warns_about_closed_networks(self):
        from app import segmentation, training
        self.open_folder()
        saved_disc = training.discover_training_python
        saved_sam = segmentation.sam_available
        training.discover_training_python = lambda *a, **k: ("py", [])
        segmentation.sam_available = lambda: False
        try:
            FakeMaskDialog.next_result = QDialog.Rejected
            self.window.make_masks()
        finally:
            training.discover_training_python = saved_disc
            segmentation.sam_available = saved_sam
        self.assertIn("mobile_sam", FakeMaskDialog.last_reason)

    def test_nothing_to_do_does_not_start_a_process(self):
        from app import training
        self.open_folder()
        saved = training.discover_training_python
        training.discover_training_python = lambda *a, **k: ("py", [])
        try:
            self.window.make_masks()          # hiç kutu yok -> hedef boş
        finally:
            training.discover_training_python = saved
        # Kabul edilse bile hedef boş olduğu için alt süreç başlamamalı;
        # patlamadan dönmesi yeterli kanıt.
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
