# State-Level Sales Forecasting System

## Overview
This repository contains a production-ready, end-to-end time series forecasting system. It is designed as a backend service that processes historical sales data, automatically trains and evaluates multiple machine learning models, and serves 8-week sales forecasts across various states via a REST API. 

The architecture bridges the gap between raw data analysis and production engineering, ensuring that forecasts are not just generated in an isolated notebook, but are reliably accessible to downstream applications.

## Technical Approach & Feature Engineering

To generate highly accurate forecasts, the system does not simply feed raw dates into algorithms. Instead, it relies on robust feature engineering to expose underlying patterns—like trends, seasonality, and volatility—to the machine learning models. 

### 1. Lag Features (Capturing Historical Context)
To predict what will happen next week, the most valuable information is often what happened in recent weeks. 
- We engineered **Lag Features** (`t-1`, `t-4`, `t-8`), which provide the models with exact sales figures from 1 week, 4 weeks, and 8 weeks prior. 
- **Why it matters:** This allows the models to establish a baseline and recognize short-term momentum, anchoring future predictions to recent reality rather than distant history.

### 2. Rolling Statistics (Smoothing Volatility)
Sales data is inherently noisy and prone to sudden spikes or drops.
- We calculated a **4-Week Rolling Mean** to smooth out these weekly anomalies, revealing the true underlying direction of the sales trend.
- We also generated a **Rolling Standard Deviation**, which measures volatility. 
- **Why it matters:** By understanding whether sales are stable or highly fluctuating, the models can adjust their confidence and predictions accordingly.

### 3. Temporal and Holiday Features (Understanding Seasonality)
Consumer behavior is heavily driven by the calendar.
- We extracted explicit time-based features, including the **Month** and **Week of the Year**.
- We integrated the `holidays` library to automatically flag **US Public Holidays**.
- **Why it matters:** This prevents the models from confusing a predictable holiday sales spike with permanent business growth, allowing for accurate seasonal adjustments.

## Model Architecture & Automatic Selection

Different statistical and machine learning models excel at different types of patterns. Rather than guessing which algorithm works best globally, this system dynamically evaluates four distinct approaches on a per-state basis:

1. **SARIMA (Seasonal Autoregressive Integrated Moving Average)**: A robust statistical model that mathematically accounts for repeating seasonal cycles and underlying trends.
2. **Facebook Prophet**: An additive regression model developed by Meta, specifically engineered to handle strong seasonal effects, missing data, and holiday disruptions gracefully.
3. **XGBoost**: A powerful gradient-boosting algorithm. Unlike traditional time-series models, XGBoost treats forecasting as a supervised learning problem, utilizing our engineered lag and rolling features to make highly precise, rule-based predictions.
4. **LSTM (Long Short-Term Memory)**: A deep learning neural network designed for sequence data. It retains long-term memory of past patterns while selectively "forgetting" irrelevant noise, making it highly effective for complex, non-linear trends.

**The Automatic Selection Pipeline:** 
For every individual state, the system splits the historical data sequentially, reserving the most recent 8 weeks as a validation set. It trains all four models, calculates the Root Mean Squared Error (RMSE) on the validation set, and autonomously selects the lowest-error model to generate the final future forecast.

## API Documentation & Usage

The system exposes its predictions through a professional, high-performance **FastAPI** backend. 

### Running the System Locally

1. **Environment Setup**:
   Ensure Python 3.11 is installed, then create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Mac/Linux
   source venv/bin/activate
   ```
   Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Automated Pipeline**:
   Execute the orchestrator script to process data, engineer features, train all models across all states, and save the best results:
   ```bash
   python run_pipeline.py
   ```
   *Note: This process performs intensive training across multiple algorithms and may take several minutes to complete.*

3. **Start the API Server**:
   Launch the FastAPI backend:
   ```bash
   uvicorn src.api:app --reload
   ```

4. **Access the Endpoints**:
   Navigate to the auto-generated Swagger UI documentation at: 
   👉 **http://localhost:8000/docs**
   
   Available endpoints:
   - `GET /states`: Retrieves a list of all states available for forecasting.
   - `GET /forecast/{state}`: Returns the exact 8-week forecasted values for the requested state, along with metadata detailing which algorithm was dynamically selected to produce the result.
