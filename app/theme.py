"""
Açık ve karanlık tema paletleri.

Saatlerce ekrana bakan bir etiketleyici için karanlık tema konfor değil,
göz sağlığı meselesidir. İki katman kullanılır:

  1. QPalette — Qt'nin kendi çizdiği her şeyin (metin imleci, seçim rengi,
     pasif metin) doğru renkte olmasını sağlar.
  2. QSS      — kenar ovallikleri, hover/pressed geri bildirimi ve boşluklar.

Sadece QSS yazmak yetmez: QPalette olmadan pasif metinler ve düzenleme
imleçleri sistem temasından kalır ve koyu zeminde okunmaz hâle gelir.

Renkler tek bir sözlükte toplanır; böylece iki tema arasında kayma olmaz ve
yeni bir tema eklemek yalnızca yeni bir sözlük yazmak demektir.
"""

from PyQt5.QtGui import QColor, QPalette

DARK = "dark"
LIGHT = "light"

# window   : panel zemini            base     : giriş alanı / liste zemini
# surface  : kart, araç çubuğu       border   : ince ayraçlar
# text     : ana metin               muted    : ikincil metin
# accent   : vurgu (seçim, odak)     danger   : yıkıcı eylem
TOKENS = {
    DARK: {
        "window": "#2b2d31", "base": "#232428", "surface": "#33353b",
        "surface_hover": "#3d4046", "surface_pressed": "#4a4d54",
        "border": "#3f424a", "text": "#e3e5e8", "muted": "#9aa0a6",
        "disabled": "#6c7078", "accent": "#3b82f6", "accent_hover": "#2f6fe0",
        "accent_text": "#ffffff", "danger": "#ef4444",
        "selection_soft": "#2f4d7a",
    },
    LIGHT: {
        "window": "#f2f3f5", "base": "#ffffff", "surface": "#ffffff",
        "surface_hover": "#eaecef", "surface_pressed": "#dde0e4",
        "border": "#d3d7dd", "text": "#1f2023", "muted": "#5f6368",
        "disabled": "#9aa0a6", "accent": "#1a73e8", "accent_hover": "#1666cf",
        "accent_text": "#ffffff", "danger": "#d93025",
        "selection_soft": "#d7e5fb",
    },
}

# Tuval arka planı temayla birlikte değişir
CANVAS_BACKGROUND = {DARK: "#1e1f22", LIGHT: "#9aa0a6"}
HINT_COLOR = {DARK: TOKENS[DARK]["muted"], LIGHT: TOKENS[LIGHT]["muted"]}


def tokens(mode: str) -> dict:
    """Bilinmeyen bir mod gelirse koyu temaya düşer (arayüz asla renksiz kalmaz)."""
    return TOKENS.get(mode, TOKENS[DARK])


def apply(app, mode: str = DARK) -> None:
    app.setStyle("Fusion")
    app.setPalette(build_palette(mode))
    app.setStyleSheet(stylesheet(mode))


def build_palette(mode: str) -> QPalette:
    c = tokens(mode)
    palette = QPalette()
    text = QColor(c["text"])
    window = QColor(c["window"])
    accent = QColor(c["accent"])

    palette.setColor(QPalette.Window, window)
    palette.setColor(QPalette.WindowText, text)
    palette.setColor(QPalette.Base, QColor(c["base"]))
    palette.setColor(QPalette.AlternateBase, QColor(c["surface"]))
    palette.setColor(QPalette.ToolTipBase, QColor(c["surface"]))
    palette.setColor(QPalette.ToolTipText, text)
    palette.setColor(QPalette.Text, text)
    palette.setColor(QPalette.Button, window)
    palette.setColor(QPalette.ButtonText, text)
    palette.setColor(QPalette.BrightText, QColor(c["danger"]))
    palette.setColor(QPalette.Link, accent)
    palette.setColor(QPalette.Highlight, accent)
    palette.setColor(QPalette.HighlightedText, QColor(c["accent_text"]))

    disabled = QColor(c["disabled"])
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        palette.setColor(QPalette.Disabled, role, disabled)
    palette.setColor(QPalette.Disabled, QPalette.Highlight, QColor(c["border"]))
    return palette


def _dark_palette() -> QPalette:        # geriye dönük uyumluluk
    return build_palette(DARK)


def _light_palette() -> QPalette:       # geriye dönük uyumluluk
    return build_palette(LIGHT)


def stylesheet(mode: str) -> str:
    """
    Uygulamanın tamamına uygulanan stil sayfası.

    Bilinçli kısıtlar:
      * QGraphicsView'e (tuval) dokunulmaz — çizim performansı ve piksel
        hizası stil motoruna bırakılmaz.
      * QComboBox/QSpinBox'ın ok alt-denetimleri stillenmez; onları
        stillemek resim gerektirir, aksi hâlde oklar görünmez olur.
      * QWidget'e genel kural yazılmaz: oradaki bir font-size, widget'ların
        kendi setFont() çağrılarını (eğitim günlüğünün monospace yazı tipi
        gibi) sessizce ezer.
    """
    c = tokens(mode)
    return f"""
QMainWindow, QDialog {{ background: {c['window']}; }}
QToolTip {{
    color: {c['text']}; background-color: {c['surface']};
    border: 1px solid {c['border']}; border-radius: 4px; padding: 4px 6px;
}}

QPushButton {{
    background-color: {c['surface']}; border: 1px solid {c['border']};
    border-radius: 6px; padding: 6px 14px; min-height: 18px;
}}
QPushButton:hover {{ background-color: {c['surface_hover']};
                     border-color: {c['accent']}; }}
QPushButton:pressed {{ background-color: {c['surface_pressed']}; }}
QPushButton:focus {{ border: 1px solid {c['accent']}; }}
QPushButton:disabled {{ color: {c['disabled']}; background-color: {c['window']}; }}
QPushButton:default {{ background-color: {c['accent']};
                       border-color: {c['accent']}; color: {c['accent_text']}; }}
QPushButton:default:hover {{ background-color: {c['accent_hover']}; }}
QPushButton:flat {{ border: none; background: transparent; }}

QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {c['base']}; border: 1px solid {c['border']};
    border-radius: 6px; padding: 4px 8px;
    selection-background-color: {c['accent']};
    selection-color: {c['accent_text']};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {c['accent']};
}}

QListWidget, QTreeWidget, QTableWidget, QListView, QTreeView, QTableView {{
    background-color: {c['base']}; border: 1px solid {c['border']};
    border-radius: 6px; outline: none;
}}
QListWidget::item, QTreeWidget::item {{
    padding: 5px 6px; border-radius: 4px; margin: 1px 2px;
}}
QListWidget::item:hover, QTreeWidget::item:hover {{
    background: {c['selection_soft']};
}}
QListWidget::item:selected, QTreeWidget::item:selected,
QTableWidget::item:selected {{
    background: {c['accent']}; color: {c['accent_text']};
}}
QHeaderView::section {{
    background-color: {c['surface']}; color: {c['muted']};
    border: none; border-bottom: 1px solid {c['border']}; padding: 5px 8px;
}}

QGroupBox {{
    border: 1px solid {c['border']}; border-radius: 8px;
    margin-top: 12px; padding-top: 8px; font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 10px; padding: 0 5px; color: {c['muted']};
}}
QTabWidget::pane {{ border: 1px solid {c['border']}; border-radius: 6px; top: -1px; }}
QTabBar::tab {{
    background: transparent; color: {c['muted']}; padding: 7px 14px;
    border: 1px solid transparent;
    border-top-left-radius: 6px; border-top-right-radius: 6px;
}}
QTabBar::tab:hover {{ color: {c['text']}; }}
QTabBar::tab:selected {{
    background: {c['base']}; color: {c['text']};
    border-color: {c['border']}; border-bottom-color: {c['base']};
}}

QMenuBar {{ background: {c['window']}; border-bottom: 1px solid {c['border']}; }}
QMenuBar::item {{ padding: 6px 11px; background: transparent; border-radius: 5px; }}
QMenuBar::item:selected {{ background: {c['surface_hover']}; }}
QMenu {{
    background: {c['surface']}; border: 1px solid {c['border']};
    border-radius: 8px; padding: 5px;
}}
QMenu::item {{ padding: 6px 26px 6px 22px; border-radius: 5px; }}
QMenu::item:selected {{ background: {c['accent']}; color: {c['accent_text']}; }}
QMenu::item:disabled {{ color: {c['disabled']}; }}
QMenu::separator {{ height: 1px; background: {c['border']}; margin: 5px 8px; }}
QStatusBar {{
    background: {c['window']}; border-top: 1px solid {c['border']};
    color: {c['muted']};
}}
QStatusBar::item {{ border: none; }}
QToolBar {{
    background: {c['window']}; border-bottom: 1px solid {c['border']};
    spacing: 4px; padding: 3px;
}}
QToolButton {{ border: 1px solid transparent; border-radius: 6px; padding: 5px 9px; }}
QToolButton:hover {{ background: {c['surface_hover']}; border-color: {c['border']}; }}
QToolButton:pressed, QToolButton:checked {{
    background: {c['accent']}; color: {c['accent_text']};
}}

QScrollBar:vertical {{ background: transparent; width: 11px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 2px; }}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
    background: {c['border']}; border-radius: 5px;
    min-height: 28px; min-width: 28px;
}}
QScrollBar::handle:hover {{ background: {c['muted']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSplitter::handle {{ background: {c['border']}; }}
QSplitter::handle:horizontal {{ width: 2px; }}
QSplitter::handle:vertical   {{ height: 2px; }}
QProgressBar {{
    background: {c['base']}; border: 1px solid {c['border']};
    border-radius: 6px; text-align: center; height: 16px;
}}
QProgressBar::chunk {{ background: {c['accent']}; border-radius: 5px; }}
QCheckBox, QRadioButton {{ spacing: 7px; }}

/* İşaret kutucukları BİLEREK stillenir. Koyu zeminde Fusion'ın işaretsiz
   kutucuğu neredeyse görünmez oluyor; sınıf listesinde bu, "sınıf gizli"
   durumunun fark edilmemesi demek — kullanıcı çizdiği kutuyu göremiyor ve
   sebebini anlamıyor. Dolu/boş ayrımı burada net.
   Not: alt-denetim stillenince Qt kendi tikini çizmez; işaretli hâl tik
   yerine dolu vurgu rengiyle gösterilir. */
QCheckBox::indicator, QRadioButton::indicator,
QListWidget::indicator, QTreeWidget::indicator {{
    width: 14px; height: 14px;
    border: 1px solid {c['muted']}; background: {c['base']};
}}
QCheckBox::indicator, QListWidget::indicator, QTreeWidget::indicator {{
    border-radius: 3px;
}}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover,
QListWidget::indicator:hover {{ border-color: {c['accent']}; }}
QCheckBox::indicator:checked, QRadioButton::indicator:checked,
QListWidget::indicator:checked, QTreeWidget::indicator:checked {{
    background: {c['accent']}; border-color: {c['accent']};
}}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{
    border-color: {c['disabled']}; background: {c['window']};
}}

QSlider::groove:horizontal {{
    background: {c['border']}; height: 4px; border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {c['accent']}; width: 14px; margin: -6px 0; border-radius: 7px;
}}
QLabel[hint="true"] {{ color: {c['muted']}; }}
"""


def _stylesheet(mode: str) -> str:      # geriye dönük uyumluluk
    return stylesheet(mode)
