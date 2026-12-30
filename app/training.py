"""
Model eğitimi altyapısı ve model kütüphanesi.

Tasarım kararı: eğitim `ultralytics` + `torch` ister, bu ikisi paketlenmiş
uygulamaya ~2 GB ekler. Bu yüzden eğitim, uygulamanın İÇİNDE değil, proje
klasörünün yanında kurulan AYRI bir Python ortamında alt süreç olarak çalışır.
Uygulama sadece komutu kurar, çıktıyı okur ve biten modeli ONNX olarak
kütüphaneye kaydeder. Böylece `.exe` küçük kalır, eğitim yeteneği isteğe bağlı olur.

Bu modül Qt bilmez; süreç yönetimi `train_dialog.py` tarafındadır.
"""

import json
import os
import re
import shutil
import sys
from typing import Dict, List, Optional, Sequence, Tuple

MODELS_DIRNAME = "models"
TRAIN_ENV_DIRNAME = ".venv-train"
WORK_DIRNAME = "_train"
DATASET_DIRNAME = "_train_dataset"
RUN_NAME = "run"

# Alt sürecin bize yazdığı makine-okunur işaretler (çıktı ayrıştırmayı
# kırılganlıktan kurtarır: ilerleme metni değişse de bunlar sabittir)
MARK_BEST = "LABELER_BEST::"
MARK_ONNX = "LABELER_ONNX::"
MARK_ERROR = "LABELER_ERROR::"
MARK_DEVICE = "LABELER_DEVICE::"

BASE_MODELS = ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt")

_EPOCH_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s")
_METRICS_RE = re.compile(
    r"^\s*all\s+\d+\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")


# ------------------------------------------------------------------ yollar
def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def base_python() -> str:
    """Eğitim ortamını kurmak için kullanılabilecek Python. Exe'de boştur."""
    return "" if is_frozen() else sys.executable


def venv_python(env_dir: str) -> str:
    if os.name == "nt":
        return os.path.join(env_dir, "Scripts", "python.exe")
    return os.path.join(env_dir, "bin", "python")


def training_env_dir(project_dir: str) -> str:
    return os.path.join(project_dir, TRAIN_ENV_DIRNAME)


# --------------------------------------------- Gömülü (taşınabilir) ortam
#
# Tam çevrimdışı dağıtımda exe'nin yanında şu ağaç bulunur:
#
#   YOLO_Etiketleyici.exe
#   runtime/
#       python/python.exe          <- taşınabilir Python (torch, ultralytics)
#       weights/yolov8n.pt ...     <- temel ağırlıklar, indirme yok
#       weights/mobile_sam.pt      <- kutudan maske üretimi
#       ultralytics_cfg/           <- YOLO_CONFIG_DIR: yazılabilir, font gömülü
#       wheels/cuda/               <- NVIDIA varsa yükseltme tekerlekleri
#
# Bu ağaç varsa hiçbir şey internetten indirilmez. Yoksa program eskisi gibi
# makinedeki Python'ları tarar; iki kip de desteklenir.

RUNTIME_DIRNAME = "runtime"


def app_dir() -> str:
    """Exe'nin (ya da kaynaktan çalışırken deponun) bulunduğu klasör."""
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def runtime_dir() -> str:
    return os.path.join(app_dir(), RUNTIME_DIRNAME)


def bundled_python() -> Optional[str]:
    """
    Exe'nin yanındaki taşınabilir Python. Yoksa None.

    Birden çok yerleşim denenir: paket 'runtime/python' ile üretilir, ama
    elle kurulmuş bir sanal ortam da kabul edilir.
    """
    base = runtime_dir()
    adaylar = [
        os.path.join(base, "python", "python.exe" if os.name == "nt" else "python"),
        venv_python(os.path.join(base, "python")),
        venv_python(base),
        os.path.join(app_dir(), "python", "python.exe" if os.name == "nt" else "python"),
    ]
    for yol in adaylar:
        if os.path.isfile(yol):
            return yol
    return None


def bundled_weights_dir() -> Optional[str]:
    """Temel ağırlıkların gömülü klasörü. Yoksa None."""
    yol = os.path.join(runtime_dir(), "weights")
    return yol if os.path.isdir(yol) else None


def bundled_weight(name: str) -> Optional[str]:
    """
    Verilen temel modelin gömülü dosyası, örn. 'yolov8n.pt'.

    Çevrimdışı makinede bu şart: ultralytics, adıyla verilen bir modeli
    bulamazsa onu internetten indirmeye çalışır ve eğitim 'bağlantı yok'
    diye düşer.
    """
    klasor = bundled_weights_dir()
    if not klasor:
        return None
    yol = os.path.join(klasor, os.path.basename(name))
    return yol if os.path.isfile(yol) else None


def resolve_base_model(name: str) -> str:
    """Temel model adını, varsa gömülü dosya yoluna çevirir."""
    if not name:
        return name
    if os.path.isabs(name) and os.path.isfile(name):
        return name
    return bundled_weight(name) or name


def offline_env() -> Dict[str, str]:
    """
    Alt süreçlere verilecek ek ortam değişkenleri.

    ultralytics açılışta sürüm denetimi yapar, eksik font indirir ve ayar
    dosyasını kullanıcı profiline yazar. Çevrimdışı makinede bunların her
    biri ya uzun bir zaman aşımı ya da sessiz bir hata demektir; yazılabilir
    ve önceden doldurulmuş bir yapılandırma klasörü vererek hepsini
    kapatıyoruz.
    """
    degerler: Dict[str, str] = {}
    cfg = os.path.join(runtime_dir(), "ultralytics_cfg")
    if os.path.isdir(cfg):
        degerler["YOLO_CONFIG_DIR"] = cfg
        degerler["MPLCONFIGDIR"] = cfg
    if bundled_python():
        # Paket çevrimdışı çalışmak üzere üretildi: ağ denemesi yapılmasın.
        degerler["YOLO_OFFLINE"] = "1"
        degerler["HF_HUB_OFFLINE"] = "1"
        degerler["NO_ALBUMENTATIONS_UPDATE"] = "1"
    return degerler


def subprocess_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """os.environ + çevrimdışı ayarlar; alt süreç çağrılarında kullanılır."""
    ortam = dict(os.environ)
    ortam.update(offline_env())
    if extra:
        ortam.update(extra)
    return ortam


def has_nvidia_gpu() -> bool:
    """
    NVIDIA sürücüsü var mı — torch'a gerek kalmadan, anında.

    Paket CPU torch ile gelir; bu doğruysa ilk açılışta CUDA tekerlekleri
    kurulabilir. nvidia-smi çalıştırmak yerine varlığına bakıyoruz, çünkü
    çalıştırmak saniyeler sürebiliyor ve arayüzü dondurur.
    """
    if shutil.which("nvidia-smi"):
        return True
    if os.name == "nt":
        for kok in (os.environ.get("SystemRoot", "C:\\Windows"),):
            if os.path.isfile(os.path.join(kok, "System32", "nvml.dll")):
                return True
    return os.path.exists("/proc/driver/nvidia/version")


def cuda_wheels_dir() -> Optional[str]:
    yol = os.path.join(runtime_dir(), "wheels", "cuda")
    return yol if os.path.isdir(yol) else None


def cuda_upgrade_command(python_exe: str) -> Optional[List[str]]:
    """
    Gömülü CUDA tekerleklerinden torch'u yükseltme komutu. Ağ kullanmaz.

    --no-index: paketin içindeki tekerleklerden başka hiçbir yere bakmaz,
    böylece çevrimdışı makinede takılmaz.
    """
    klasor = cuda_wheels_dir()
    if not klasor:
        return None
    return [python_exe, "-m", "pip", "install", "--no-index",
            "--find-links", klasor, "--upgrade", "torch", "torchvision"]


def find_training_python(project_dir: str) -> Optional[str]:
    """Proje yanında kurulmuş eğitim ortamı varsa onun python'unu döndürür."""
    if not project_dir:
        return None
    candidate = venv_python(training_env_dir(project_dir))
    return candidate if os.path.isfile(candidate) else None


# --------------------------------------------- Python yorumlayıcısı keşfi
#
# "Python seçiniz" diyaloğu kullanıcıyı zorlar: makinede birden çok Python
# olur ve hangisinde ultralytics kurulu olduğunu kullanıcı bilmez; yanlışını
# seçince eğitim sessizce başlamaz. Bu yüzden önce biz arıyoruz.
#
# Arama iki aşamalıdır:
#   1. Ucuz tarama (burada): aday yorumlayıcıların site-packages klasöründe
#      ultralytics var mı diye dosya sistemine bakılır. Hiç alt süreç
#      başlatılmaz, dolayısıyla anlıktır ve arayüzü dondurmaz.
#   2. Pahalı doğrulama (train_dialog): yalnızca kazanan aday gerçekten
#      çalıştırılıp sürüm ve GPU bilgisi alınır.

def interpreter_prefix(python_exe: str) -> str:
    """python.exe yolundan kurulum kökünü çıkarır (bin/ ve Scripts/ bir üst)."""
    folder = os.path.dirname(os.path.abspath(python_exe))
    if os.path.basename(folder).lower() in ("bin", "scripts"):
        return os.path.dirname(folder)
    return folder


def site_packages_dirs(python_exe: str) -> List[str]:
    """Bu yorumlayıcıya ait olabilecek site-packages klasörleri."""
    import glob as _glob

    prefix = interpreter_prefix(python_exe)
    candidates = [
        os.path.join(prefix, "Lib", "site-packages"),        # Windows
        os.path.join(prefix, "lib", "site-packages"),
    ]
    candidates += _glob.glob(os.path.join(prefix, "lib", "python3.*",
                                          "site-packages"))
    return [path for path in candidates if os.path.isdir(path)]


def has_package(python_exe: str, package: str = "ultralytics") -> bool:
    """
    Paket, alt süreç başlatmadan, klasör bakarak aranır.

    Hem klasör hâlindeki paketleri (ultralytics/) hem de tek dosyalık ya da
    yalnızca dağıtım bilgisi bırakan kurulumları (ultralytics-8.3.0.dist-info)
    kabul eder.
    """
    import glob as _glob

    if not python_exe or not os.path.isfile(python_exe):
        return False
    for folder in site_packages_dirs(python_exe):
        if os.path.isdir(os.path.join(folder, package)):
            return True
        if os.path.isfile(os.path.join(folder, package + ".py")):
            return True
        if _glob.glob(os.path.join(folder, package + "-*.dist-info")):
            return True
    return False


def candidate_pythons(project_dir: str = "") -> List[str]:
    """
    Denenmeye değer Python yorumlayıcıları — öncelik sırasıyla, tekrarsız.

    Sıra bilinçlidir: en özelden en genele. Proje için özel kurulmuş ortam
    her zaman önce gelir, çünkü kullanıcının niyeti en net orada bellidir.
    """
    found: List[str] = []
    seen = set()

    def add(path):
        if not path:
            return
        try:
            real = os.path.normcase(os.path.realpath(path))
        except OSError:
            return
        if real in seen or not os.path.isfile(path):
            return
        seen.add(real)
        found.append(path)

    add(bundled_python())                             # exe'nin yanındaki paket
    if project_dir:                                   # proje yanındaki ortam
        add(venv_python(training_env_dir(project_dir)))
    add(base_python())                                # uygulamanın Python'u
    virtual_env = os.environ.get("VIRTUAL_ENV") or os.environ.get("CONDA_PREFIX")
    if virtual_env:
        add(venv_python(virtual_env))
    for name in ("python", "python3"):                # PATH üzerindekiler
        add(shutil.which(name))
    for path in _common_install_paths():              # yaygın konumlar
        add(path)
    return found


def _common_install_paths() -> List[str]:
    """İşletim sistemine göre Python'un tipik olarak kurulduğu yerler."""
    import glob as _glob

    home = os.path.expanduser("~")
    patterns: List[str] = []
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA",
                               os.path.join(home, "AppData", "Local"))
        patterns += [
            os.path.join(local, "Programs", "Python", "Python3*", "python.exe"),
            os.path.join("C:\\", "Python3*", "python.exe"),
            os.path.join(home, "anaconda3", "python.exe"),
            os.path.join(home, "miniconda3", "python.exe"),
            os.path.join(home, "anaconda3", "envs", "*", "python.exe"),
            os.path.join(home, "miniconda3", "envs", "*", "python.exe"),
        ]
    else:
        patterns += [
            "/usr/bin/python3",
            "/usr/local/bin/python3",
            os.path.join(home, "anaconda3", "bin", "python"),
            os.path.join(home, "miniconda3", "bin", "python"),
            os.path.join(home, "miniconda3", "envs", "*", "bin", "python"),
        ]
    results: List[str] = []
    for pattern in patterns:
        results.extend(sorted(_glob.glob(pattern), reverse=True))  # yeni önce
    return results


def discover_training_python(project_dir: str = "") -> Tuple[Optional[str],
                                                             List[str]]:
    """
    Ultralytics'i kurulu olan ilk yorumlayıcıyı bulur.

    Dönüş: (bulunan_veya_None, denenen_adaylar)
    Hiçbirinde ultralytics yoksa None döner — bu durumda arayüz kurulum
    teklif eder; kullanıcıyı "python.exe seç" diyaloğuna atmaz.
    """
    candidates = candidate_pythons(project_dir)
    for path in candidates:
        if has_package(path, "ultralytics"):
            return path, candidates
    return None, candidates


def install_package_command(python_exe: str, *packages: str) -> List[str]:
    """
    Seçilen yorumlayıcıya paket kuran komut — argümanlar her zaman liste.

    Liste biçimi şart: yol boşluk içerdiğinde ("C:\\Program Files\\...")
    tek metinlik komut satırı parçalanır ve komut yanlış çalışır.
    """
    return [python_exe, "-m", "pip", "install", *packages]


def export_onnx_command(python_exe: str, weights_path: str,
                        imgsz: int = 640, opset: int = 12) -> List[str]:
    """
    Bir .pt ağırlığını .onnx'e çeviren komut.

    Neden gerekli: uygulama (ve özellikle .exe) torch/ultralytics taşımaz —
    taşısaydı kurulum 2 GB'ı aşardı. Bu yüzden .pt dosyaları, ultralytics'in
    kurulu olduğu eğitim ortamında bir kez ONNX'e çevrilir; uygulama sadece
    hafif onnxruntime ile tahmin yapar.
    """
    code = (
        "import sys\n"
        "from ultralytics import YOLO\n"
        "try:\n"
        f"    out = YOLO(sys.argv[1]).export(format='onnx', imgsz={int(imgsz)}, "
        f"opset={int(opset)})\n"
        f"    print('{MARK_ONNX}' + str(out))\n"
        "except Exception as exc:\n"
        f"    print('{MARK_ERROR}' + repr(exc))\n"
        "    sys.exit(1)\n"
    )
    return [python_exe, "-c", code, weights_path]


def parse_marked(output: str, mark: str) -> Optional[str]:
    """Alt sürecin çıktısındaki işaretli satırdan değeri çeker."""
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith(mark):
            return stripped[len(mark):].strip()
    return None


def quote_command(parts: Sequence[str]) -> str:
    """
    Komutu günlüğe yazmak için okunur hâle getirir.

    Yalnızca gösterim içindir: gerçek çalıştırma her zaman liste ile yapılır.
    Boşluk içeren parçalar tırnaklanır ki kullanıcı satırı kopyalayıp
    terminale yapıştırdığında aynı komut çalışsın.
    """
    out = []
    for part in parts:
        text = str(part)
        if not text:
            out.append('""')
        elif any(ch.isspace() for ch in text) or '"' in text:
            out.append('"' + text.replace('"', '\\"') + '"')
        else:
            out.append(text)
    return " ".join(out)


def work_dir(project_dir: str) -> str:
    return os.path.join(project_dir, WORK_DIRNAME)


def dataset_dir(project_dir: str) -> str:
    return os.path.join(project_dir, DATASET_DIRNAME)


def models_dir(project_dir: str) -> str:
    return os.path.join(project_dir, MODELS_DIRNAME)


# ------------------------------------------------------------------ kurulum
def setup_commands(python_exe: str, env_dir: str) -> List[Tuple[str, List[str]]]:
    """
    Eğitim ortamını kuran komut dizisi: (açıklama, [program, *argümanlar]).

    Sırayla çalıştırılır; biri başarısız olursa zincir durur.
    """
    target_python = venv_python(env_dir)
    return [
        ("Sanal ortam oluşturuluyor", [python_exe, "-m", "venv", env_dir]),
        ("pip güncelleniyor",
         [target_python, "-m", "pip", "install", "--upgrade", "pip", "--quiet"]),
        ("ultralytics kuruluyor (~2 GB, bu adım uzun sürer)",
         [target_python, "-m", "pip", "install", "ultralytics", "onnx"]),
    ]


def python_version_warning() -> str:
    """
    torch/ultralytics, çok yeni Python sürümleri için genellikle geç paket
    yayınlar. Kurulum saatlerce sürüp başarısız olmasın diye önceden uyarıyoruz.
    """
    major, minor = sys.version_info[:2]
    if (major, minor) >= (3, 13):
        return (f"Bu Python sürümü ({major}.{minor}) için PyTorch henüz hazır "
                f"paket yayınlamamış olabilir; kurulum başarısız olabilir. "
                f"Eğitim ortamı için Python 3.12 önerilir — kurup "
                f"'Var Olan Python'u Seç' ile gösterebilirsiniz. Bu, "
                f"uygulamanın kendi çalıştığı Python'u etkilemez.")
    return ""


def probe_command(python_exe: str) -> List[str]:
    """Verilen Python'da ultralytics var mı, GPU var mı?"""
    code = (
        "import json,sys\n"
        "info={'python':sys.version.split()[0]}\n"
        "try:\n"
        "    import ultralytics; info['ultralytics']=ultralytics.__version__\n"
        "except Exception as e:\n"
        "    info['ultralytics']=None; info['error']=str(e)\n"
        "try:\n"
        "    import torch\n"
        "    info['torch']=torch.__version__\n"
        "    info['cuda']=bool(torch.cuda.is_available())\n"
        "    info['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''\n"
        "except Exception:\n"
        "    info['torch']=None; info['cuda']=False; info['gpu']=''\n"
        "print('PROBE::'+json.dumps(info))\n"
    )
    return [python_exe, "-c", code]


def parse_probe(output: str) -> dict:
    for line in output.splitlines():
        if line.startswith("PROBE::"):
            try:
                return json.loads(line[len("PROBE::"):])
            except ValueError:
                return {}
    return {}


# ------------------------------------------------------------------ eğitim
def default_options(image_count: int, has_gpu: bool = False) -> dict:
    """
    Veri seti büyüklüğüne göre makul varsayılanlar.

    Küçük setlerde daha çok epoch ve RAM önbelleği; büyük setlerde tam tersi.
    Toplu iş boyutu GPU'da otomatik (-1), CPU'da sabit ve düşük tutulur.
    """
    if image_count <= 0:
        image_count = 1
    if image_count < 100:
        epochs = 150
    elif image_count < 500:
        epochs = 120
    elif image_count < 2000:
        epochs = 80
    else:
        epochs = 60
    return {
        "base_model": "yolov8n.pt",
        "epochs": epochs,
        "imgsz": 640,
        "batch": 0,                       # 0 = otomatik
        "patience": max(20, epochs // 4),
        "cache": image_count <= 3000,     # RAM'e sığar, her epoch'ta diskten okumaz
        "workers": 2 if os.name == "nt" else 4,
        "device": "",                     # "" = otomatik
        "seed": 0,
    }


def describe_training_source(python_exe: str, project_dir: str = "") -> str:
    """Bulunan yorumlayıcının nereden geldiğini kullanıcı diliyle söyler."""
    if not python_exe:
        return "bulunamadı"
    try:
        hedef = os.path.normcase(os.path.realpath(python_exe))
    except OSError:
        hedef = os.path.normcase(python_exe)

    def ayni(baska):
        if not baska:
            return False
        try:
            return os.path.normcase(os.path.realpath(baska)) == hedef
        except OSError:
            return False

    if ayni(bundled_python()):
        return "uygulamayla gelen taşınabilir ortam"
    if project_dir and ayni(venv_python(training_env_dir(project_dir))):
        return "proje klasöründeki eğitim ortamı"
    if ayni(base_python()):
        return "uygulamanın kendi Python'u"
    return "sistemde kurulu Python"


def build_config(data_yaml: str, project_dir: str, options: dict) -> dict:
    merged = dict(options or {})
    # Temel model adı ('yolov8n.pt') gömülü dosyaya çevrilir. Çevrimdışı
    # makinede şart: ultralytics bulamadığı modeli indirmeye çalışır.
    merged["base_model"] = resolve_base_model(merged.get("base_model", ""))
    merged.update({
        "data": os.path.abspath(data_yaml),
        "project": os.path.abspath(work_dir(project_dir)),
        "name": RUN_NAME,
    })
    return merged


TRAIN_SCRIPT = '''# Etiketleme Aracı tarafından üretildi - eğitim alt süreci
import json
import sys
from pathlib import Path

def main():
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    from ultralytics import YOLO

    batch = cfg.get("batch") or 0
    device = cfg.get("device") or None
    try:
        import torch
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False
    print("{device_mark}" + ("cuda" if has_cuda else "cpu"), flush=True)
    if not batch:
        batch = -1 if has_cuda else 8

    model = YOLO(cfg["base_model"])
    model.train(
        data=cfg["data"],
        epochs=int(cfg["epochs"]),
        imgsz=int(cfg["imgsz"]),
        batch=batch,
        workers=int(cfg.get("workers", 2)),
        device=device,
        project=cfg["project"],
        name=cfg["name"],
        exist_ok=True,
        patience=int(cfg.get("patience", 30)),
        cache=bool(cfg.get("cache", False)),
        seed=int(cfg.get("seed", 0)),
        verbose=True,
        plots=False,
    )

    best = Path(model.trainer.best)
    print("{best_mark}" + str(best), flush=True)

    exported = YOLO(str(best)).export(
        format="onnx", opset=12, dynamic=False, simplify=False,
        imgsz=int(cfg["imgsz"]))
    print("{onnx_mark}" + str(exported), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:            # hata alt süreçte kalmasın, arayüze taşınsın
        import traceback
        traceback.print_exc()
        print("{error_mark}" + str(exc), flush=True)
        sys.exit(1)
'''


def write_job(project_dir: str, config: dict) -> Tuple[str, str]:
    """Eğitim betiğini ve yapılandırmasını diske yazar; (betik, config) döndürür."""
    folder = work_dir(project_dir)
    os.makedirs(folder, exist_ok=True)
    script_path = os.path.join(folder, "train_job.py")
    config_path = os.path.join(folder, "train_config.json")

    source = TRAIN_SCRIPT.format(device_mark=MARK_DEVICE, best_mark=MARK_BEST,
                                 onnx_mark=MARK_ONNX, error_mark=MARK_ERROR)
    with open(script_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(source)
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
    return script_path, config_path


def parse_line(line: str) -> Optional[dict]:
    """
    Eğitim çıktısındaki bir satırı yorumlar.

    Dönüş: {"kind": "epoch"|"metrics"|"best"|"onnx"|"error"|"device", ...} veya None.
    """
    text = line.rstrip()
    if not text:
        return None

    if text.startswith(MARK_BEST):
        return {"kind": "best", "path": text[len(MARK_BEST):].strip()}
    if text.startswith(MARK_ONNX):
        return {"kind": "onnx", "path": text[len(MARK_ONNX):].strip()}
    if text.startswith(MARK_ERROR):
        return {"kind": "error", "message": text[len(MARK_ERROR):].strip()}
    if text.startswith(MARK_DEVICE):
        return {"kind": "device", "device": text[len(MARK_DEVICE):].strip()}

    metrics = _METRICS_RE.match(text)
    if metrics:
        precision, recall, map50, map95 = (float(v) for v in metrics.groups())
        return {"kind": "metrics", "precision": precision, "recall": recall,
                "map50": map50, "map50_95": map95}

    epoch = _EPOCH_RE.match(text)
    if epoch:
        current, total = int(epoch.group(1)), int(epoch.group(2))
        if 0 < current <= total:
            return {"kind": "epoch", "current": current, "total": total}
    return None


# ------------------------------------------------------------------ kütüphane
class ModelLibrary:
    """
    Proje klasöründeki `models/` dizininde duran modeller.

    Hem uygulamanın kendi eğittiği ONNX'ler hem de dışarıdan içe aktarılan
    ağırlıklar burada durur; menü bu klasörü okur. Böylece "modeli nereye
    koymuştum" sorusu ortadan kalkar.
    """

    EXTENSIONS = (".onnx", ".pt", ".pth")

    def __init__(self, project_dir: str):
        self.project_dir = project_dir or ""
        self.directory = models_dir(self.project_dir) if self.project_dir else ""

    def ensure(self) -> str:
        if self.directory:
            os.makedirs(self.directory, exist_ok=True)
        return self.directory

    def list_models(self) -> List[str]:
        """Yeniden eskiye doğru sıralı model dosyaları (.onnx / .pt / .pth)."""
        if not self.directory or not os.path.isdir(self.directory):
            return []
        entries = []
        for name in os.listdir(self.directory):
            if not name.lower().endswith(self.EXTENSIONS):
                continue
            path = os.path.join(self.directory, name)
            if os.path.isfile(path):
                try:
                    entries.append((os.path.getmtime(path), path))
                except OSError:
                    entries.append((0.0, path))
        entries.sort(reverse=True)
        return [path for _, path in entries]

    def import_model(self, source_path: str, name: str = "") -> str:
        """
        Dışarıdan bir model dosyasını kütüphaneye kopyalar (uzantısı korunur).

        Aynı adda bir dosya varsa üzerine yazmak yerine sona sayı eklenir:
        kullanıcının daha önce içe aktardığı bir model sessizce kaybolmaz.
        """
        if not os.path.isfile(source_path):
            raise FileNotFoundError(source_path)
        extension = os.path.splitext(source_path)[1].lower()
        if extension not in self.EXTENSIONS:
            raise ValueError(f"Desteklenmeyen model biçimi: {extension}")
        self.ensure()

        stem = safe_name(name) or safe_name(
            os.path.splitext(os.path.basename(source_path))[0]) or "model"
        target = os.path.join(self.directory, stem + extension)
        counter = 2
        while os.path.exists(target) and \
                os.path.abspath(target) != os.path.abspath(source_path):
            target = os.path.join(self.directory, f"{stem}_{counter}{extension}")
            counter += 1
        if os.path.abspath(source_path) != os.path.abspath(target):
            shutil.copy2(source_path, target)
        return target

    def register(self, source_path: str, name: str) -> str:
        """Eğitilmiş ONNX'i kütüphaneye kopyalar; hedef yolu döndürür."""
        if not os.path.isfile(source_path):
            raise FileNotFoundError(source_path)
        self.ensure()
        target = os.path.join(self.directory, (safe_name(name) or "model") + ".onnx")
        if os.path.abspath(source_path) != os.path.abspath(target):
            shutil.copy2(source_path, target)
        return target

    def write_metadata(self, model_path: str, metadata: dict) -> None:
        """Modelin yanına eğitim bilgilerini yazar (ne zaman, hangi sınıflar, mAP)."""
        sidecar = os.path.splitext(model_path)[0] + ".json"
        try:
            with open(sidecar, "w", encoding="utf-8") as handle:
                json.dump(metadata, handle, ensure_ascii=False, indent=2)
        except OSError:
            pass

    def read_metadata(self, model_path: str) -> dict:
        sidecar = os.path.splitext(model_path)[0] + ".json"
        if not os.path.isfile(sidecar):
            return {}
        try:
            with open(sidecar, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}


def safe_name(name: str) -> str:
    """Dosya adı olarak güvenli hale getirir."""
    cleaned = re.sub(r"[^\w\-.]+", "_", (name or "").strip(), flags=re.UNICODE)
    return cleaned.strip("._")


def suggest_model_name(class_names: Sequence[str], existing: Sequence[str]) -> str:
    """aku -> aku_v1, aku_v2 ... ; çok sınıflıysa 'model_v1'."""
    stem = safe_name(class_names[0]) if len(class_names) == 1 else "model"
    stem = stem or "model"
    taken = {os.path.splitext(os.path.basename(path))[0].lower()
             for path in existing}
    index = 1
    while f"{stem}_v{index}".lower() in taken:
        index += 1
    return f"{stem}_v{index}"


def describe_model(path: str, metadata: Dict) -> str:
    """Menüde gösterilecek kısa açıklama."""
    name = os.path.splitext(os.path.basename(path))[0]
    parts = [name]
    classes = metadata.get("classes")
    if classes:
        parts.append(f"{len(classes)} sınıf")
    map50 = metadata.get("map50")
    if isinstance(map50, (int, float)) and map50 > 0:
        parts.append(f"mAP50 {map50:.2f}")
    return "  ·  ".join(parts)
