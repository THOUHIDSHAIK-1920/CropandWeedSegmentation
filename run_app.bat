@echo off
:: Add MSYS2 MinGW-w64 binary directory to path for OpenCV DLLs
set PATH=C:\msys64\mingw64\bin;%PATH%

:: Start the application
echo Starting Crop & Weed Segmentation GUI App...
start build\CropWeedApp.exe
