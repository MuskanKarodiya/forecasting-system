# State-Level Sales Forecasting System 📈

Welcome to the **End-to-End Time Series Forecasting System**. This project is a production-ready backend service designed to accurately predict the next 8 weeks of sales across different states. 

Rather than relying on a single algorithm, this system acts like a smart automated data scientist: it trains multiple different models, holds a competition to see which one makes the most accurate predictions on recent data, and then serves the winner's predictions through a professional REST API.

---

## 🧠 How It Works (For Non-Technical Readers)

Forecasting the future isn't magic; it's about finding hidden patterns in the past. To help our models learn these patterns, we engineer special "hints" (features) from the raw data. Here is what we used and why:

### 1. "Looking in the Rearview Mirror" (Lag Features)
If you want to know how much a store will sell this week, a great starting point is asking: *"How much did they sell exactly one week ago? Or 4 weeks ago?"*
These are called **Lag Features**. By giving the model the sales numbers from exactly `t-1` (1 week ago), `t-4` (4 weeks ago), and `t-8` (8 weeks ago), we teach the model to look back at recent history to predict the immediate future.

### 2. "Smoothing Out the Bumps" (Rolling Mean & Standard Deviation)
Sales can be spiky—one week might be unusually high, the next unusually low. To help the model understand the broader trend rather than getting confused by spikes, we calculate a **Rolling Mean** (the average of the last 4 weeks). We also calculate the **Rolling Standard Deviation** (how wildly the sales are fluctuating). This tells the model if a business is steadily growing or if it's currently highly volatile.

### 3. "Calendar Context" (Holidays, Months, and Weeks)
People buy differently in December than they do in March, and definitely differently on Thanksgiving week. We extracted the specific month and week of the year, and used a library to flag **US Public Holidays**. This ensures the models know *when* spikes are expected.

---

## 🤖 The Competitors (Our Machine Learning Models)

We trained four distinctly different types of AI/statistical models to ensure we capture all possible patterns:

1. **ARIMA / SARIMA (The Traditional Statistician)**: 
   A classic, highly reliable statistical method that looks at the direct relationship between past points and future points, specifically accounting for repeating seasonal cycles.
   
2. **Facebook Prophet (The Trend Tracker)**: 
   Developed by Facebook, this model is incredibly good at handling business data with strong seasonality (like weekly or yearly cycles) and doesn't easily break when there is missing data or sudden holiday spikes.

3. **XGBoost (The Decision Maker)**: 
   A highly aggressive and powerful "Tree-based" machine learning model. It looks at all our engineered features (lags, holidays, rolling averages) and asks thousands of "Yes/No" questions to arrive at an accurate prediction.

4. **LSTM / Deep Learning (The Pattern Recognizer)**: 
   A neural network designed specifically for sequences of data. It has a "memory" that allows it to remember long-term trends and forget irrelevant noise, making it great for highly complex patterns.

**The Selection Process:** For every single state, the system trains all four of these models, tests them against the most recent 8 weeks of real data, measures the error, and permanently selects the one that performed the best.

---

## 🚀 How to Run the Project

### 1. Setup the Environment
Make sure you have Python 3.11 installed. Create and activate your virtual environment:
```bash
# Windows
python -m venv venv
venv\Scripts\activate
```

Install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the Training Pipeline
To process the data, build the features, and train the models, run the orchestrator script:
```bash
python run_pipeline.py
```
*Note: This will take a few minutes as it trains 4 models for every single state.*

### 3. Start the API Server
Once training is complete, start the backend server to serve the predictions:
```bash
uvicorn src.api:app --reload
```

### 4. View the Forecasts
Open your browser and navigate to the automatically generated interactive documentation:
👉 **[http://localhost:8000/docs](http://localhost:8000/docs)**

From here, you can easily test the endpoints:
- `GET /states`: See a list of all available states.
- `GET /forecast/{state}`: Get the 8-week sales forecast for a specific state, along with the name of the winning model that generated it.
