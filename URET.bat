@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"
title YOLO Etiketleyici - urun uretimi

REM ============================================================
REM  TEK DOSYA. Bastan sona her seyi yapar:
REM    1. Python bulur, yoksa kurar
REM    2. Paketleri kurar
REM    3. Testleri calistirir (gecmezse durur)
REM    4. Gereksiz dosyalari siler
REM    5. Kodu GitHub'a gonderir
REM    6. .exe uretir ve ICINDEKI bilesenleri dogrular
REM    7. Tam cevrimdisi paketi uretir ve arsivler
REM ============================================================

set LOG=%~dp0urun_log.txt
echo URET baslangic: %DATE% %TIME% > "%LOG%"

echo ============================================================
echo   YOLO ETIKETLEYICI - URUN URETIMI
echo.
echo   Bu islem 30-60 dakika surer ve yaklasik 4 GB indirir.
echo   Internet bu makinede gerekli; hedef makinelerde degil.
echo   Pencereyi kapatmayin.
echo ============================================================
echo.
set /p ONAY="Baslatmak icin E yazip Enter'a basin: "
if /i not "!ONAY!"=="E" goto :bitir
echo.

REM ================= 1. Python =================
echo [1/7] Python araniyor...
call :python_bul
if not defined PY (
    echo       bulunamadi, kuruluyor ^(winget^)...
    echo PYTHON KURULUYOR >> "%LOG%"
    winget install --id Python.Python.3.12 -e --source winget --accept-package-agreements --accept-source-agreements >> "%LOG%" 2>&1
    call :python_bul
)
if not defined PY (
    echo.
    echo HATA: Python kurulamadi. https://www.python.org/downloads/ adresinden
    echo elle kurun ve "Add python.exe to PATH" kutusunu isaretleyin.
    goto :bitir
)
echo       !PY!
echo PYTHON = !PY! >> "%LOG%"
echo.

REM ================= 2. Paketler =================
echo [2/7] Paketler kuruluyor...
echo ---- PAKETLER ---- >> "%LOG%"
!PY! -m pip install --upgrade pip >> "%LOG%" 2>&1
!PY! -m pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 (
    echo HATA: paket kurulumu basarisiz. urun_log.txt dosyasina bakin.
    goto :bitir
)
!PY! -m pip install pyinstaller >> "%LOG%" 2>&1
echo       tamam
echo.

REM ================= 3. Testler =================
echo [3/7] Testler calisiyor ^(yaklasik 3 dakika^)...
echo ---- TESTLER ---- >> "%LOG%"
!PY! -m tests.run_all >> "%LOG%" 2>&1
if errorlevel 1 (
    echo.
    echo ============================================================
    echo  TESTLER BASARISIZ. Urun uretilmedi, hicbir sey gonderilmedi.
    echo  urun_log.txt dosyasini Claude'a verin.
    echo ============================================================
    goto :bitir
)
for /f "delims=" %%L in ('findstr /c:"Toplam:" "%LOG%"') do echo       %%L
echo.

REM ================= 4. Temizlik =================
echo [4/7] Gereksiz dosyalar siliniyor...
echo ---- TEMIZLIK ---- >> "%LOG%"
taskkill /F /IM "YOLO_Etiketleyici.exe" >nul 2>&1
for %%F in (
    YAYINLA.bat EXE_YAP.bat EXE2.bat EXE3.bat EXE4.bat
    TEMIZLE_VE_EXE.bat PAKET_YAP.bat CALISTIR.bat DENETLE.bat
    build_exe.bat
    exe_log.txt yayinla_log.txt paket_log.txt
    oz_denetim.txt oz_denetim_exe.txt oz_denetim_kaynak.txt
    python python3 YOLO_Etiketleyici.spec
) do (
    if exist "%%F" (
        git rm --cached -q --ignore-unmatch "%%F" >> "%LOG%" 2>&1
        del /q "%%F" >nul 2>&1
        echo       silindi: %%F
    )
)
if exist build rmdir /s /q build >nul 2>&1
echo       tamam
echo.

REM ================= 5. GitHub =================
echo [5/7] Kod GitHub'a gonderiliyor...
echo ---- GIT ---- >> "%LOG%"
git add -A >> "%LOG%" 2>&1
git commit -m "feat: faz 1 urunu - cevrimdisi paket, otomatik etiketleme, kutudan maske (v0.3.0)" >> "%LOG%" 2>&1
git push origin main >> "%LOG%" 2>&1
if errorlevel 1 (
    echo       UYARI: push basarisiz - urun uretimine devam ediliyor.
    echo PUSH HATASI >> "%LOG%"
) else (
    git tag -f v0.3.0 >> "%LOG%" 2>&1
    git push -f origin v0.3.0 >> "%LOG%" 2>&1
    echo       tamam
)
echo.

REM ================= 6. EXE =================
echo [6/7] .exe uretiliyor ^(5-15 dakika^)...
echo ---- EXE ---- >> "%LOG%"

if exist dist rmdir /s /q dist >nul 2>&1
if exist "dist\YOLO_Etiketleyici.exe" (
    echo HATA: eski exe silinemiyor. Program acik olabilir, kapatip tekrar deneyin.
    echo ESKI EXE SILINEMEDI >> "%LOG%"
    goto :bitir
)

REM onnxruntime klasoru: for /f icinde tirnaklar yuzunden sessizce bos
REM donuyordu, bu yuzden gecici dosya uzerinden okunuyor.
set ORTDIR=
set ORTTMP=%TEMP%\ort_yol.txt
if exist "%ORTTMP%" del /q "%ORTTMP%" >nul 2>&1
!PY! -c "import onnxruntime,os;print(os.path.dirname(onnxruntime.__file__))" > "%ORTTMP%" 2>nul
if exist "%ORTTMP%" set /p ORTDIR=<"%ORTTMP%"
if defined ORTDIR if not exist "!ORTDIR!" set ORTDIR=
echo ORTDIR = [!ORTDIR!] >> "%LOG%"

set CV=
!PY! -c "import cv2" >nul 2>&1 && set CV=--collect-binaries cv2
set ORTAK=--onefile --windowed --name "YOLO_Etiketleyici" --clean --noconfirm --runtime-hook rthook_preload.py --exclude-module torch --exclude-module ultralytics --exclude-module matplotlib --exclude-module pandas --exclude-module tkinter --exclude-module PySide2 --exclude-module PySide6 --exclude-module PyQt6 --exclude-module scipy --exclude-module IPython !CV!

REM onnxruntime PyInstaller'in analiz alt surecinde cokuyor (0xC0000005),
REM bu yuzden analizden cikarilip klasoru oldugu gibi exe'ye gomuluyor.
if defined ORTDIR (
    echo       onnxruntime gomuluyor...
    !PY! -m PyInstaller !ORTAK! --exclude-module onnxruntime --add-data "!ORTDIR!;onnxruntime" main.py >> "%LOG%" 2>&1
)
if not exist "dist\YOLO_Etiketleyici.exe" (
    echo       yedek yontem deneniyor ^(onnxruntime olmadan^)...
    echo YONTEM 2 >> "%LOG%"
    if exist dist rmdir /s /q dist >nul 2>&1
    if exist YOLO_Etiketleyici.spec del /q YOLO_Etiketleyici.spec >nul 2>&1
    !PY! -m PyInstaller !ORTAK! --exclude-module onnxruntime main.py >> "%LOG%" 2>&1
)
if not exist "dist\YOLO_Etiketleyici.exe" (
    echo.
    echo HATA: exe uretilemedi. urun_log.txt dosyasini Claude'a verin.
    echo EXE BASARISIZ >> "%LOG%"
    goto :bitir
)

for %%S in ("dist\YOLO_Etiketleyici.exe") do set /a MB=%%~zS/1048576
echo       derlendi: !MB! MB

REM Rapor olusmazsa elimizdeki exe ESKI surumdur: sahte basari olmasin.
set RAPOR=%~dp0oz_denetim_exe.txt
if exist "%RAPOR%" del /q "%RAPOR%" >nul 2>&1
"dist\YOLO_Etiketleyici.exe" --selftest "%RAPOR%"
set EXE_KOD=!errorlevel!
echo EXE SELFTEST = !EXE_KOD! >> "%LOG%"
if not exist "%RAPOR%" (
    echo.
    echo HATA: exe oz denetim raporu uretmedi - eski surum olabilir.
    echo RAPOR OLUSMADI >> "%LOG%"
    goto :bitir
)
echo ---- EXE OZ DENETIM ---- >> "%LOG%"
type "%RAPOR%" >> "%LOG%"
echo.
type "%RAPOR%"
echo.

REM ================= 7. Cevrimdisi paket =================
echo [7/7] Cevrimdisi paket uretiliyor ^(20-40 dakika^)...
echo ---- PAKET ---- >> "%LOG%"
!PY! tools\make_bundle.py --zip >> "%LOG%" 2>&1
if errorlevel 1 (
    echo.
    echo HATA: paket uretilemedi. urun_log.txt dosyasini Claude'a verin.
    echo PAKET BASARISIZ >> "%LOG%"
    goto :bitir
)

del /q "%RAPOR%" >nul 2>&1
echo URETIM TAMAM >> "%LOG%"

echo.
echo ============================================================
echo   FAZ 1 URUNU HAZIR
echo.
echo   paket\ klasorundeki klasoru hedef makineye kopyalayin,
echo   BASLAT.bat dosyasina cift tiklasinlar. Kurulum, yonetici
echo   yetkisi, Python ve internet GEREKMEZ.
echo.
if !EXE_KOD! EQU 0 (
    echo   Etiketleme + model egitimi + tahmin: CALISIYOR
) else (
    echo   DIKKAT: tahmin ^(predict^) calismiyor - rapora bakin.
)
echo ============================================================
if exist "%~dp0paket" start "" "%~dp0paket"
goto :bitir

REM ---------------------------------------------------------
:python_bul
set PY=
for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "%PROGRAMFILES%\Python313\python.exe"
    "%PROGRAMFILES%\Python312\python.exe"
    "C:\Python313\python.exe"
    "C:\Python312\python.exe"
    "C:\Python311\python.exe"
) do if exist "%%~P" if not defined PY set PY="%%~P"
if not defined PY py -3 -c "import sys" >nul 2>&1 && set PY=py -3
goto :eof

:bitir
echo.
pause
