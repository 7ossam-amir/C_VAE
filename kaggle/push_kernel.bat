@echo off
setlocal
echo Pushing private Kaggle script kernel hossamamir/cvae-date-generator...
kaggle kernels push -p "%~dp0kernel" --accelerator NvidiaTeslaT4
endlocal
