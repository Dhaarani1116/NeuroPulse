import pandas as pd
from model import generate_synthetic_data

# Test with Titanic dataset (more complex with missing values)
print("Testing NeuroPulse with Titanic Dataset...")
print("=" * 50)

file_path = "sample_titanic.csv"
num_rows = 30

try:
    # Generate synthetic data
    synthetic_data = generate_synthetic_data(file_path, num_rows)
    
    # Load original data for comparison
    original_data = pd.read_csv(file_path)
    
    print("Synthetic Data Generation Successful!")
    print(f"Original dataset: {original_data.shape[0]} rows x {original_data.shape[1]} columns")
    print(f"Synthetic dataset: {synthetic_data.shape[0]} rows x {synthetic_data.shape[1]} columns")
    print(f"Columns: {list(original_data.columns)}")
    
    print("\nOriginal Data Sample:")
    print(original_data.head())
    
    print("\nSynthetic Data Sample:")
    print(synthetic_data.head())
    
    print("\nMissing values in original data:")
    print(original_data.isnull().sum())
    
    print("\nMissing values in synthetic data:")
    print(synthetic_data.isnull().sum())
    
    # Save synthetic data
    synthetic_data.to_csv("synthetic_titanic_demo.csv", index=False)
    print(f"\nSynthetic data saved to 'synthetic_titanic_demo.csv'")
    
    print("\nDemo completed successfully!")
    
except Exception as e:
    print(f"Error: {str(e)}")
