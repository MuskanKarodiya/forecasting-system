import pandas as pd
import numpy as np
import holidays
import os

def create_features(filepath):
    print("Loading preprocessed data...")
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Sort just to be safe
    df = df.sort_values(['State', 'Date']).reset_index(drop=True)
    
    print("Creating Lag Features...")
    # The assignment specifically asks for Lag t-1, t-7, t-30
    df['Lag_1'] = df.groupby('State')['Total'].shift(1)
    df['Lag_7'] = df.groupby('State')['Total'].shift(7)
    df['Lag_30'] = df.groupby('State')['Total'].shift(30)
    
    print("Creating Rolling Features...")
    # Using window=4 for 4-week moving average (approx 1 month)
    df['Rolling_Mean_4'] = df.groupby('State')['Total'].transform(lambda x: x.rolling(window=4, min_periods=1).mean())
    df['Rolling_Std_4'] = df.groupby('State')['Total'].transform(lambda x: x.rolling(window=4, min_periods=1).std())
    df['Rolling_Std_4'] = df['Rolling_Std_4'].fillna(0)
    
    print("Creating Time Features...")
    df['Month'] = df['Date'].dt.month
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
    
    print("Creating Holiday Flag...")
    us_holidays = holidays.US()
    def is_holiday_week(date):
        # A simple check: if any day in the week following 'Date' is a holiday
        week_dates = pd.date_range(date, periods=7)
        for d in week_dates:
            if d in us_holidays:
                return 1
        return 0
        
    df['Is_Holiday'] = df['Date'].apply(is_holiday_week)
    
    # Fill NAs in lag features so we don't lose too much data
    df['Lag_1'] = df.groupby('State')['Lag_1'].bfill().fillna(0)
    df['Lag_7'] = df.groupby('State')['Lag_7'].bfill().fillna(0)
    df['Lag_30'] = df.groupby('State')['Lag_30'].bfill().fillna(0)
    
    return df

if __name__ == "__main__":
    df_features = create_features('data/processed/weekly_sales.csv')
    df_features.to_csv('data/processed/features.csv', index=False)
    print("Feature engineering complete. Saved to data/processed/features.csv")
