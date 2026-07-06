import pandas as pd
from model import generate_synthetic_data

# Test the synthetic data generation with the downloaded iris dataset
print("Testing NeuroPulse with Iris Dataset...")
print("=" * 50)

# Load the iris dataset
file_path = "sample_iris.csv"
num_rows = 50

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
    
    print("\nOriginal Data Statistics:")
    print(original_data.describe())
    
    print("\nSynthetic Data Statistics:")
    print(synthetic_data.describe())
    
    # Save synthetic data
    synthetic_data.to_csv("synthetic_iris_demo.csv", index=False)
    print(f"\nSynthetic data saved to 'synthetic_iris_demo.csv'")
    
    print("\nDemo completed successfully!")
    
except Exception as e:
    print(f"Error: {str(e)}")
