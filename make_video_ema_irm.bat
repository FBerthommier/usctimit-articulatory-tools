@echo off
setlocal
REM ============================================================
REM  make_video_ema_irm.bat
REM  Reconstruction complete d'une video composite EMA/IRM :
REM  SPARC + CTW (IRM -> EMA), panneau EMA/PCA/ellipse + EMA
REM  projetee sur l'IRM (recette plot2irm), ralenti x4, MP4
REM  avec bande son.
REM
REM  Usage :
REM    make_video_ema_irm.bat                      (sequence par defaut ci-dessous)
REM    make_video_ema_irm.bat 006_010              (nom de sequence en argument)
REM    make_video_ema_irm.bat 006_010 F5           (sequence + locuteur)
REM    options supplementales passees telles quelles (ex: --slowdown 2)
REM
REM  Sortie : outputs\video_ema_irm\usctimit_ema_<spk>_<fname>\
REM ============================================================

REM --- A ADAPTER (une fois) : racine de la base USC-TIMIT et ffmpeg ---
if "%USCTIMIT_ROOT%"=="" set USCTIMIT_ROOT=P:\Pythoncode\Ema2polar\USC-TIMIT\OneDrive_1_16-06-2025
if "%FFMPEG_PATH%"==""   set FFMPEG_PATH=P:\ffmpeg\ffmpeg.exe

REM --- Sequence a traiter : argument, sinon valeur ci-dessous ---
set FNAME=%1
if "%FNAME%"=="" set FNAME=001_005
set SPK=%2
if "%SPK%"=="" set SPK=F1

cd /d %~dp0
set MPLBACKEND=Agg
echo === video EMA/IRM : %SPK% %FNAME% (base : %USCTIMIT_ROOT%) ===
python realign\video_ema_irm.py --speaker %SPK% --fname %FNAME% --usc-timit-root "%USCTIMIT_ROOT%" %3 %4 %5 %6
if errorlevel 1 (echo ERREUR & exit /b 1)
echo === Termine : voir outputs\video_ema_irm\ (dossier de la sequence %SPK% %FNAME%) ===
