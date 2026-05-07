@echo off
REM -----------------------------------------------------
REM Simple Batch Script for Local Speech-to-Text
REM -----------------------------------------------------

set "INPUT_DIR=C:\Users\icebi\Downloads\propAudio"
set "OUTPUT_DIR=C:\Users\icebi\Downloads\propText"

echo ====================================================
echo Checking directories...
if not exist "%INPUT_DIR%" (
    echo Creating input directory: %INPUT_DIR%
    mkdir "%INPUT_DIR%"
)
if not exist "%OUTPUT_DIR%" (
    echo Creating output directory: %OUTPUT_DIR%
    mkdir "%OUTPUT_DIR%"
)

echo ====================================================
echo Running Speech-to-Text processor...
echo Put your audio files in the '%INPUT_DIR%' folder!
echo Output text will be saved in the '%OUTPUT_DIR%' folder.
echo ====================================================

REM If you created a virtual environment, uncomment the line below:
REM call venv\Scripts\activate.bat

python transcribe_local.py --input_dir "%INPUT_DIR%" --output_dir "%OUTPUT_DIR%" --model "large-v3"

echo.
echo Processing complete! Check the "%OUTPUT_DIR%" folder for results.
pause
