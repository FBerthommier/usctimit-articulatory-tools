@echo off
setlocal
REM ============================================================
REM  make_video_ema_irm.bat
REM  Full reconstruction of a composite EMA/MRI video:
REM  SPARC + CTW (MRI -> EMA), EMA/PCA/ellipse panel + EMA
REM  projected onto the MRI (plot2irm recipe), x4 slowdown, MP4
REM  with a soundtrack.
REM
REM  Usage:
REM    make_video_ema_irm.bat                      (default sequence below)
REM    make_video_ema_irm.bat 006_010              (sequence name as argument)
REM    make_video_ema_irm.bat 006_010 F5           (sequence + speaker)
REM    additional options passed as-is (e.g. --slowdown 2)
REM
REM  Output: outputs\video_ema_irm\usctimit_ema_<spk>_<fname>\
REM ============================================================

REM --- TO ADAPT (once): root of the USC-TIMIT corpus and ffmpeg ---
if "%USCTIMIT_ROOT%"=="" set USCTIMIT_ROOT=P:\Pythoncode\Ema2polar\USC-TIMIT\OneDrive_1_16-06-2025
if "%FFMPEG_PATH%"==""   set FFMPEG_PATH=P:\ffmpeg\ffmpeg.exe

REM --- Sequence to process: argument, otherwise value below ---
set FNAME=%1
if "%FNAME%"=="" set FNAME=001_005
set SPK=%2
if "%SPK%"=="" set SPK=F1

cd /d %~dp0
set MPLBACKEND=Agg
echo === EMA/MRI video: %SPK% %FNAME% (corpus: %USCTIMIT_ROOT%) ===
python usc_tools\render\video_ema_irm.py --speaker %SPK% --fname %FNAME% --usc-timit-root "%USCTIMIT_ROOT%" %3 %4 %5 %6
if errorlevel 1 (echo ERROR & exit /b 1)
echo === Done: see outputs\video_ema_irm\ (folder of sequence %SPK% %FNAME%) ===
