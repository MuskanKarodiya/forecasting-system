import pandas as pd
import numpy as np
import os

def load_and_preprocess_data(filepath):
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    print("Cleaning 'Total' column...")
    df['Total'] = df['Total'].astype(str).str.replace(',', '', regex=False).str.replace(' ', '', regex=False).astype(float)
    
    print("Parsing 'Date' column...")
    # Attempt to parse with mixed format, assuming default order
    try:
        df['Date'] = pd.to_datetime(df['Date'], format='mixed')
    except ValueError:
        df['Date'] = pd.to_datetime(df['Date'])
        
    print("Aggregating data by State and week...")
    df_grouped = df.groupby(['State', 'Date'])['Total'].sum().reset_index()
    
    all_states = df_grouped['State'].unique()
    min_date = df_grouped['Date'].min()
    max_date = df_grouped['Date'].max()
    
    print(f"Date range: {min_date} to {max_date}")
    
    full_dates = pd.date_range(start=min_date, end=max_date, freq='W-MON')
    
    resampled_data = []
    for state in all_states:
        state_data = df_grouped[df_grouped['State'] == state].copy()
        state_data.set_index('Date', inplace=True)
        
        # Resample to weekly and sum
        state_weekly = state_data.resample('W-MON').sum()
        
        # Reindex to full date range
        state_weekly = state_weekly.reindex(full_dates)
        
        # Handle missing values: linear interpolation
        state_weekly['Total'] = state_weekly['Total'].interpolate(method='linear')
        state_weekly['Total'] = state_weekly['Total'].bfill().fillna(0)
        
        state_weekly['State'] = state
        state_weekly.reset_index(inplace=True)
        state_weekly.rename(columns={'index': 'Date'}, inplace=True)
        resampled_data.append(state_weekly)
        
    final_df = pd.concat(resampled_data, ignore_index=True)
    return final_df

if __name__ == "__main__":
    df = load_and_preprocess_data('Forecasting_Data.csv')
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv('data/processed/weekly_sales.csv', index=False)
    print("Data processing complete. Saved to data/processed/weekly_sales.csv")
