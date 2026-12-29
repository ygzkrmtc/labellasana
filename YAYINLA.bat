@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"
title YOLO Etiketleyici - v0.2.0 yayinlama

set LOG=%~dp0yayinla_log.txt
echo YAYINLA baslangic: %DATE% %TIME% > "%LOG%"

echo ============================================================
echo  YOLO Etiketleyici v0.2.0
echo  Her sey yayinla_log.txt dosyasina da yaziliyor.
echo ============================================================
echo.

REM ---------- 1) Python bul ----------
set PY=
for %%C in ("py -3" "python" "python3") do (
    %%~C -c "import sys;print(sys.version)" >nul 2>&1
    if not errorlevel 1 (
        set PY=%%~C
        goto :python_bulundu
    )
)
call :ara_disk
if defined PY goto :python_bulundu

echo Python bulunamadi. Kuruluyor (winget)... Bu birkac dakika surebilir.
echo PYTHON YOK - winget ile kuruluyor >> "%LOG%"
echo.
winget install --id Python.Python.3.12 -e --source winget --accept-package-agreements --accept-source-agreements >> "%LOG%" 2>&1
echo.
echo Kurulum bitti, Python aranıyor...
call :ara_disk
if not defined PY (
    echo PYTHON HALA YOK >> "%LOG%"
    echo.
    echo HATA: Python kurulamadi. yayinla_log.txt dosyasini Claude'a verin.
    echo Elle kurmak icin: https://www.python.org/downloads/
    echo Kurulumda "Add python.exe to PATH" kutusunu ISARETLEYIN.
    goto :bitir
)

:python_bulundu
echo [1/4] Python: !PY!
echo PYTHON = !PY! >> "%LOG%"
!PY! -c "import sys;print('surum', sys.version)" >> "%LOG%" 2>&1
echo.

REM ---------- 2) Paketler ----------
echo [2/4] Paketler kuruluyor (birkac dakika)...
echo ---- PIP ---- >> "%LOG%"
!PY! -m pip install --upgrade pip >> "%LOG%" 2>&1
!PY! -m pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 (
    echo PIP HATASI >> "%LOG%"
    echo.
    echo HATA: paket kurulumu basarisiz. yayinla_log.txt dosyasini Claude'a verin.
    goto :bitir
)
echo       tamam
echo.

REM ---------- 3) Testler ----------
echo [3/4] Testler calisiyor (yaklasik 2 dakika, sabirla bekleyin)...
echo ---- TESTLER ---- >> "%LOG%"
!PY! -m tests.run_all >> "%LOG%" 2>&1
if errorlevel 1 (
    echo TESTLER BASARISIZ >> "%LOG%"
    echo.
    echo ============================================================
    echo  TESTLER BASARISIZ. GitHub'a HICBIR SEY gonderilmedi.
    echo  yayinla_log.txt dosyasini Claude'a verin.
    echo ============================================================
    goto :bitir
)
for /f "delims=" %%L in ('findstr /c:"Toplam:" "%LOG%"') do echo       %%L
echo TESTLER GECTI >> "%LOG%"
echo.

REM ---------- 4) GitHub ----------
echo [4/4] GitHub'a gonderiliyor...
echo ---- GIT ---- >> "%LOG%"
git add -A >> "%LOG%" 2>&1
git commit -m "feat: v0.2.0 - sinif degistirme kapsami, .pt model destegi, ortam kesfi, sinif renk isaretleri, gizli sinif numaralandirma hatasi" -m "Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>" >> "%LOG%" 2>&1
git push origin main >> "%LOG%" 2>&1
if errorlevel 1 (
    echo PUSH HATASI >> "%LOG%"
    echo.
    echo HATA: push basarisiz. yayinla_log.txt dosyasini Claude'a verin.
    goto :bitir
)
git tag -f v0.2.0 >> "%LOG%" 2>&1
git push -f origin v0.2.0 >> "%LOG%" 2>&1
git log --oneline -3 >> "%LOG%" 2>&1
echo PUSH TAMAM >> "%LOG%"

echo.
echo ============================================================
echo  TAMAM. v0.2.0 GitHub'da.
echo  Sirada: build_exe.bat ile .exe uretmek.
echo ============================================================
goto :bitir

REM ---------- yardimci: diskte python ara ----------
:ara_disk
for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "%PROGRAMFILES%\Python313\python.exe"
    "%PROGRAMFILES%\Python312\python.exe"
    "%PROGRAMFILES%\Python311\python.exe"
    "C:\Python313\python.exe"
    "C:\Python312\python.exe"
    "C:\Python311\python.exe"
) do (
    if exist "%%~P" (
        set PY="%%~P"
        goto :eof
    )
)
goto :eof

:bitir
echo.
echo Gunluk: %LOG%
pause
