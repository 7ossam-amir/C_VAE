@echo off
setlocal
set DATASET_DIR=%~dp0dataset
set SOURCE_DATA=%~dp0..\data.txt

if not exist "%SOURCE_DATA%" (
  echo Could not find data.txt at "%SOURCE_DATA%".
  exit /b 1
)

copy /Y "%SOURCE_DATA%" "%DATASET_DIR%\data.txt" >nul
echo Uploading private Kaggle dataset hossamamir/cvae-date-data...
kaggle datasets create -p "%DATASET_DIR%" -r skip
if errorlevel 1 (
  echo Dataset may already exist. Creating a new version instead...
  kaggle datasets version -p "%DATASET_DIR%" -m "Update CVAE date data" -r skip
)
endlocal

