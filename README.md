# Unified Admission Platform

Simple Flask app for admission counseling and prediction.

## Run

```powershell
pip install -r requirements.txt
$env:GEMINI_API_KEY="AIzaSyD_YEDLX81HX5VGWxD6uoGoU1HHkMMod-8"
python app.py
```

Open `http://127.0.0.1:5000`.

## Optional model maintenance

```powershell
python generate_data.py
python train_model.py
```
