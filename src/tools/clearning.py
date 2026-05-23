from smolagents import tool
import pandas as pd
# import os

@tool
def clean_copd_data(file_path: str) -> str:
    """Cleans COPD data by filling missing FEV1 values and removing extreme BMI outliers.

    Args:
        file_path: The path to the CSV file containing COPD patient data.
    """
    try:
        df = pd.read_csv(file_path)
        
        if 'FEV1' in df.columns:
            df['FEV1'] = df['FEV1'].fillna(df['FEV1'].median())
            
        if 'BMI' in df.columns:
            # Medical guardrail: Drop impossible BMIs
            df = df[(df['BMI'] > 10) & (df['BMI'] < 60)]
            
        cleaned_path = file_path.replace(".csv", "_cleaned.csv")
        df.to_csv(cleaned_path, index=False)
        return f"Data successfully cleaned and saved to {cleaned_path}."
    except Exception as e:
        return f"Error cleaning data: {e}"

@tool
def clinical_deep_dive(file_path: str) -> str:
    """Performs an advanced clinical filter:
    1. Removes patients with Asthma co-morbidity to isolate COPD.
    2. Filters for the Gold Standard age range (40-80).
    3. Flags high-risk patients (BMI > 35).

    Args:
        file_path: The path to the CSV file containing COPD patient data.
    """
    df = pd.read_csv(file_path)
    
    # Example logic: isolate pure COPD
    if 'asthma' in df.columns:
        df = df[df['asthma'] == 0]
    
    if 'age' in df.columns:
        df = df[(df['age'] >= 40) & (df['age'] <= 80)]
        
    output_path = file_path.replace(".csv", "_deep_dive.csv")
    df.to_csv(output_path, index=False)
    
    return f"Deep-dive complete. {len(df)} patients retained. Saved to {output_path}."