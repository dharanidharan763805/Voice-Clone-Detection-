@echo off
REM Weekly safe auto-retrain. Schedule this file in Windows Task Scheduler (weekly).
REM EDIT the next line: the dataset folder you used for src.train (real/ and fake/ inside it).
set DATA=E:\deepfake-voice-detection-v2\data\scenefake
cd /d E:\deepfake-voice-detection-v2
call venv\Scripts\activate
set TMP=E:\tmp
set TEMP=E:\tmp
python -m src.auto_retrain --data "%DATA%" >> models_versions\retrain_output.log 2>&1
