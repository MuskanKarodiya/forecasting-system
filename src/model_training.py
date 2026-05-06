import pandas as pd
import numpy as np
import os
import json
import warnings
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
import logging

logging.getLogger('cmdstanpy').setLevel(logging.WARNING)
warnings.filterwarnings('ignore')

def mean_absolute_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def train_and_evaluate_models(df):
    states = df['State'].unique()
    best_forecasts = {}
    
    # We will hold out the last 8 weeks for validation
    val_weeks = 8
    
    for state in states:
        print(f"--- Training models for {state} ---")
        state_df = df[df['State'] == state].copy()
        state_df = state_df.sort_values('Date').reset_index(drop=True)
        
        if len(state_df) <= val_weeks + 30:
            print(f"Not enough data for {state}, skipping or using fallback.")
            continue
            
        train_df = state_df.iloc[:-val_weeks]
        val_df = state_df.iloc[-val_weeks:]
        
        results = {}
        forecasts = {}
        
        # 1. SARIMA
        try:
            model_arima = SARIMAX(train_df['Total'], order=(1, 1, 1), seasonal_order=(1, 1, 0, 52))
            res_arima = model_arima.fit(disp=False)
            pred_arima = res_arima.forecast(steps=val_weeks).values
            rmse_arima = np.sqrt(mean_squared_error(val_df['Total'], pred_arima))
            results['SARIMA'] = rmse_arima
            forecasts['SARIMA'] = pred_arima
        except Exception as e:
            print(f"SARIMA failed for {state}: {e}")
            
        # 2. Prophet
        try:
            prophet_train = train_df[['Date', 'Total']].rename(columns={'Date': 'ds', 'Total': 'y'})
            model_prophet = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
            model_prophet.fit(prophet_train)
            future = model_prophet.make_future_dataframe(periods=val_weeks, freq='W')
            forecast_prophet = model_prophet.predict(future)
            pred_prophet = forecast_prophet['yhat'].iloc[-val_weeks:].values
            rmse_prophet = np.sqrt(mean_squared_error(val_df['Total'], pred_prophet))
            results['Prophet'] = rmse_prophet
            forecasts['Prophet'] = pred_prophet
        except Exception as e:
            print(f"Prophet failed for {state}: {e}")
            
        # 3. XGBoost
        try:
            features = ['Lag_1', 'Lag_7', 'Lag_30', 'Rolling_Mean_4', 'Rolling_Std_4', 'Month', 'DayOfWeek', 'WeekOfYear', 'Is_Holiday']
            X_train = train_df[features]
            y_train = train_df['Total']
            X_val = val_df[features]
            
            model_xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
            model_xgb.fit(X_train, y_train)
            pred_xgb = model_xgb.predict(X_val)
            rmse_xgb = np.sqrt(mean_squared_error(val_df['Total'], pred_xgb))
            results['XGBoost'] = rmse_xgb
            forecasts['XGBoost'] = pred_xgb
        except Exception as e:
            print(f"XGBoost failed for {state}: {e}")
            
        # 4. LSTM
        try:
            scaler = MinMaxScaler()
            scaled_train = scaler.fit_transform(train_df[['Total']])
            
            X_lstm, y_lstm = [], []
            lookback = 4
            for i in range(len(scaled_train) - lookback):
                X_lstm.append(scaled_train[i:i+lookback])
                y_lstm.append(scaled_train[i+lookback])
            X_lstm, y_lstm = np.array(X_lstm), np.array(y_lstm)
            
            model_lstm = Sequential()
            model_lstm.add(LSTM(50, activation='relu', input_shape=(lookback, 1)))
            model_lstm.add(Dense(1))
            model_lstm.compile(optimizer='adam', loss='mse')
            model_lstm.fit(X_lstm, y_lstm, epochs=20, verbose=0)
            
            # Predict
            curr_seq = scaled_train[-lookback:].tolist()
            pred_lstm_scaled = []
            for _ in range(val_weeks):
                x_input = np.array(curr_seq[-lookback:]).reshape(1, lookback, 1)
                y_hat = model_lstm.predict(x_input, verbose=0)[0][0]
                pred_lstm_scaled.append([y_hat])
                curr_seq.append([y_hat])
                
            pred_lstm = scaler.inverse_transform(pred_lstm_scaled).flatten()
            rmse_lstm = np.sqrt(mean_squared_error(val_df['Total'], pred_lstm))
            results['LSTM'] = rmse_lstm
            forecasts['LSTM'] = pred_lstm
        except Exception as e:
            print(f"LSTM failed for {state}: {e}")

        if not results:
            continue
            
        best_model_name = min(results, key=results.get)
        print(f"Best model for {state}: {best_model_name} with RMSE: {results[best_model_name]}")
        
        # Now generate future 8 weeks using the best model strategy
        # For simplicity in this assignment, we will just retrain Prophet/XGBoost on FULL data or use them
        # However, to be robust, we'll implement full forecasting for Prophet as the default reliable baseline if needed,
        # but let's properly forecast with the best model.
        
        future_dates = pd.date_range(start=state_df['Date'].max() + pd.Timedelta(days=7), periods=8, freq='W-MON')
        future_forecast = []
        
        if best_model_name == 'Prophet':
            prophet_train = state_df[['Date', 'Total']].rename(columns={'Date': 'ds', 'Total': 'y'})
            m = Prophet()
            m.fit(prophet_train)
            future = m.make_future_dataframe(periods=8, freq='W')
            fcst = m.predict(future)
            future_forecast = fcst['yhat'].iloc[-8:].values.tolist()
        elif best_model_name == 'XGBoost':
            # Need features for future. We approximate by rolling forward.
            m = XGBRegressor(n_estimators=100)
            X_all = state_df[features]
            y_all = state_df['Total']
            m.fit(X_all, y_all)
            
            # Very simplistic iterative forecasting for XGBoost
            last_row = state_df.iloc[-1].copy()
            preds = []
            history_totals = state_df['Total'].tolist()
            for i in range(8):
                # Update features
                f_dict = {
                    'Lag_1': history_totals[-1],
                    'Lag_7': history_totals[-7] if len(history_totals)>=7 else 0,
                    'Lag_30': history_totals[-30] if len(history_totals)>=30 else 0,
                    'Rolling_Mean_4': np.mean(history_totals[-4:]),
                    'Rolling_Std_4': np.std(history_totals[-4:]),
                    'Month': future_dates[i].month,
                    'DayOfWeek': future_dates[i].dayofweek,
                    'WeekOfYear': future_dates[i].isocalendar().week,
                    'Is_Holiday': 0 # Simplified
                }
                x_in = pd.DataFrame([f_dict])
                p = float(m.predict(x_in)[0])
                preds.append(p)
                history_totals.append(p)
            future_forecast = preds
        elif best_model_name == 'SARIMA':
            try:
                m = SARIMAX(state_df['Total'], order=(1,1,1), seasonal_order=(1,0,0,52))
                r = m.fit(disp=False)
                future_forecast = r.forecast(steps=8).values.tolist()
            except:
                future_forecast = [state_df['Total'].mean()] * 8
        elif best_model_name == 'LSTM':
            scaler = MinMaxScaler()
            scaled_all = scaler.fit_transform(state_df[['Total']])
            curr_seq = scaled_all[-lookback:].tolist()
            preds = []
            for _ in range(8):
                x_input = np.array(curr_seq[-lookback:]).reshape(1, lookback, 1)
                y_hat = model_lstm.predict(x_input, verbose=0)[0][0]
                preds.append([y_hat])
                curr_seq.append([y_hat])
            future_forecast = scaler.inverse_transform(preds).flatten().tolist()
            
        best_forecasts[state] = {
            'best_model': best_model_name,
            'rmse': results[best_model_name],
            'dates': [d.strftime('%Y-%m-%d') for d in future_dates],
            'forecast': future_forecast
        }
        
    os.makedirs('data/model_outputs', exist_ok=True)
    with open('data/model_outputs/forecasts.json', 'w') as f:
        json.dump(best_forecasts, f, indent=4)
    print("Model training and selection complete. Forecasts saved.")

if __name__ == "__main__":
    df = pd.read_csv('data/processed/features.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    train_and_evaluate_models(df)
