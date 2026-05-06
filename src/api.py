from fastapi import FastAPI, HTTPException
import json
import os

app = FastAPI(
    title="Time Series Forecasting API",
    description="API to serve the 8-week sales forecasts for different states.",
    version="1.0.0"
)

# Load the forecasts on startup
forecasts_data = {}
FORECASTS_PATH = os.path.join(os.path.dirname(__file__), '../data/model_outputs/forecasts.json')

@app.on_event("startup")
async def load_forecasts():
    global forecasts_data
    if os.path.exists(FORECASTS_PATH):
        with open(FORECASTS_PATH, 'r') as f:
            forecasts_data = json.load(f)
    else:
        print(f"Warning: Forecast data not found at {FORECASTS_PATH}. Please run the training pipeline first.")

@app.get("/")
def read_root():
    return {"message": "Welcome to the Forecasting API. Visit /docs for Swagger UI."}

@app.get("/states")
def get_states():
    """Returns a list of all states available for forecasting."""
    if not forecasts_data:
        raise HTTPException(status_code=404, detail="Forecasts not available.")
    return {"states": list(forecasts_data.keys())}

@app.get("/forecast/{state}")
def get_forecast(state: str):
    """Returns the 8-week sales forecast for the specified state, along with the best model used."""
    if not forecasts_data:
        raise HTTPException(status_code=404, detail="Forecasts not available.")
        
    if state not in forecasts_data:
        # Case insensitive match fallback
        for s in forecasts_data:
            if s.lower() == state.lower():
                state = s
                break
        else:
            raise HTTPException(status_code=404, detail=f"State '{state}' not found.")
            
    return forecasts_data[state]
