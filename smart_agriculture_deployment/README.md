# Smart Agriculture ML Deployment

Production-ready FastAPI and Streamlit application for serving the trained Smart Agriculture pest and disease prediction model.

## Project Structure

```text
smart_agriculture_deployment/
|-- backend/
|   `-- main.py
|-- frontend/
|   `-- app.py
|-- models/
|   |-- best_tuned_model.joblib
|   |-- scaler.joblib
|   `-- shap_data.npz
|-- static/
|-- requirements.txt
|-- Dockerfile
`-- README.md
```

## Features

- Streamlit responsive dashboard with a green agriculture theme
- Manual prediction form with confidence and class probabilities
- CSV upload for batch prediction
- Downloadable prediction results
- Feature importance chart from SHAP data, with model fallback support
- FastAPI REST APIs with Swagger documentation at `/docs`
- Model and scaler loading from `models/`
- Input validation, CSV validation, logging, and structured error responses

## API Endpoints

- `GET /health` - readiness check
- `GET /metadata` - feature names, category mappings, and class labels
- `POST /predict` - single JSON prediction
- `POST /predict_csv` - batch CSV prediction
- `GET /feature_importance` - global feature importance
- `GET /docs` - Swagger UI

## Required CSV Columns

```text
Crop_Type, Soil_Type, Temperature, Humidity, Rainfall, Soil_Moisture,
pH_Level, Nitrogen_Level, Phosphorus_Level, Potassium_Level,
Irrigation_Type, Pesticide_Used, Previous_Yield_MT
```

`NPK_Total` and `Temp_Humidity_Index` are optional. If omitted, the API calculates them automatically.

Category columns can use either numeric IDs or supported labels:

- `Crop_Type`: Rice, Wheat, Maize, Cotton, Sugarcane
- `Soil_Type`: Clay, Loam, Sandy, Silt
- `Irrigation_Type`: Drip, Sprinkler, Flood
- `Pesticide_Used`: No, Yes

## Local Deployment

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the backend:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Run the frontend in a second terminal:

```bash
streamlit run frontend/app.py
```

Open:

- Frontend: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`

If the backend is hosted elsewhere, set the frontend API URL before starting Streamlit:

```bash
set SMART_AGRI_API_URL=http://your-api-host:8000
streamlit run frontend/app.py
```

On macOS/Linux:

```bash
export SMART_AGRI_API_URL=http://your-api-host:8000
streamlit run frontend/app.py
```

## Docker Deployment

Build the image:

```bash
docker build -t smart-agriculture-app .
```

Run the application:

```bash
docker run --rm -p 8000:8000 -p 8501:8501 smart-agriculture-app
```

Open `http://localhost:8501` for the Streamlit app and `http://localhost:8000/docs` for Swagger documentation.

## Example Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Crop_Type": 0,
    "Soil_Type": 1,
    "Temperature": 28,
    "Humidity": 70,
    "Rainfall": 150,
    "Soil_Moisture": 45,
    "pH_Level": 6.5,
    "Nitrogen_Level": 55,
    "Phosphorus_Level": 45,
    "Potassium_Level": 50,
    "Irrigation_Type": 0,
    "Pesticide_Used": 1,
    "Previous_Yield_MT": 5
  }'
```

## Notes

- The FastAPI app loads `best_tuned_model.joblib`, `scaler.joblib`, and optional `shap_data.npz` at startup.
- Logs are emitted to stdout for container and cloud platform collection.
- The Streamlit frontend reads schema metadata from the backend to keep UI options aligned with the model API.
