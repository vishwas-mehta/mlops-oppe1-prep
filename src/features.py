import pandas as pd
import sys

def create_features_and_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create rolling average and volume sum features, and target variable.
    Returns a DataFrame with only the features and target.
    """
    # Ensure timestamp is datetime with UTC timezone
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    
    # Sort by timestamp to ensure proper rolling calculations
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Create rolling features
    df['rolling_avg_10'] = df['close'].rolling(window=10, min_periods=1).mean()
    df['volume_sum_10'] = df['volume'].rolling(window=10, min_periods=1).sum()
    
    # Create target: 1 if price increases in next 5 steps, 0 otherwise
    df['future_close'] = df['close'].shift(-5)
    df['target'] = (df['future_close'] > df['close']).astype(int)
    
    # Drop rows with NaN in features or target
    df = df.dropna(subset=['rolling_avg_10', 'volume_sum_10', 'target'])
    
    # Return only timestamp, features, target, and stock identifier
    result_columns = ['timestamp', 'rolling_avg_10', 'volume_sum_10', 'target']
    if 'stock' in df.columns:
        result_columns.insert(1, 'stock')
    
    return df[result_columns]

def process_stock_data(input_path: str, output_path: str):
    """
    Process stock data CSV and save as Parquet with proper timestamp handling.
    """
    print(f"Processing {input_path}...")
    df = pd.read_csv(input_path)
    processed_df = create_features_and_target(df)
    
    # Save as Parquet (compatible with Feast)
    processed_df.to_parquet(output_path, index=False)
    print(f"✅ Saved to {output_path}")
    print(f"   Shape: {processed_df.shape}")
    print(f"   Timestamp dtype: {processed_df['timestamp'].dtype}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python features.py <input_csv> <output_parquet>")
        sys.exit(1)
    
    process_stock_data(sys.argv[1], sys.argv[2])
