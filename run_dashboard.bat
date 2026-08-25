@echo off
echo Starting Crop & Weed Segmentation Web Dashboard...
start http://localhost:8000
.\venv\Scripts\python.exe -m http.server 8000
