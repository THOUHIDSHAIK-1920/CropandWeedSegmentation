@echo off
echo Starting Crop & Weed Segmentation Web Dashboard...
:: Open the web browser to the local server
start "" "http://127.0.0.1:5000"
:: Start the Python Flask backend
.\venv\Scripts\python.exe app.py
