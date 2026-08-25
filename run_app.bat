@echo off
:: Add MSYS2 MinGW-w64 binary directory to path for OpenCV DLLs
set PATH=C:\msys64\mingw64\bin;%PATH%

:: Start the Smart Weed Removal Machine application
echo ====================================================
echo  SMART WEED REMOVAL SYSTEM
echo  Crop and Weed Segmentation - AgriMachine Mode
echo ====================================================
echo.
echo Controls:
echo   Sidebar ^> DEMO MODES ^> Select "Simulation" to start demo
echo   Sidebar ^> DEMO MODES ^> Select "Live Camera" for webcam
echo   Sidebar ^> "Live Dashboard" to view the machine UI
echo.
start build\CropWeedApp.exe
