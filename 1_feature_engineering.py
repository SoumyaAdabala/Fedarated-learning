# filename: 1b_feature_engineering.py
# Purpose: Calculate derived features from cleaned data for all clients.

import pandas as pd
import numpy as np
import os
from glob import glob
from pathlib import Path

print("Starting Feature Engineering...")

# ---------- 1. SETUP (SET THESE) ----------
# Directory containing your 28 "cleaned_data_sys_..." CSV files
# Assumes they are in a folder named 'cleaned' inside the main data folder
# If not, adjust the path accordingly.
cleaned_data_dir = Path(r"C:\Users\soumy\Desktop\MTP\BMS\DataSets\SOC\Data\cleaned")

# Directory where the new "features_..." CSV files will be saved
# Creates a 'features' subfolder in the same parent directory as 'cleaned'
output_features_dir = cleaned_data_dir.parent / "features"
output_features_dir.mkdir(exist_ok=True)
# ---------- End SETUP ----------


# ---------- 2. CONFIG ----------
NOMINAL_CAPACITY_Ah = 160.0 # As defined previously

# Define column groups for calculations
cell_voltage_cols = [f'U_Cell_{i}' for i in range(1, 9)]
cell_balance_cols = [f'I_CNV_Cell_{i}' for i in range(1, 9)]
temp_cols = [f'Temperature_{i}' for i in range(1, 5)]

# Define the FINAL list of columns to keep (10 features + Timestamp + Target)
FINAL_COLUMNS = [
    'Timestamp', # Keep for time context and potential sorting later
    'U_Battery', 'I_Battery', 'Power_Battery', 'C_Rate',
    'V_Cell_Mean', 'V_Cell_Diff', 'I_Balance_Mean',
    'I_Balance_AbsMean', 'Temp_Mean', 'Temp_Diff',
    'SOC_Battery' # Target variable
]

# Define memory-saving data types for reading cleaned data
dtype_spec_read = {col: np.float32 for col in ['U_Battery', 'I_Battery', 'SOC_Battery', 'U_CR', 'I_CR'] + cell_voltage_cols + cell_balance_cols + temp_cols}
dtype_spec_read['Timestamp'] = 'object' # Read as object, convert later if needed

# ---------- 3. PROCESS EACH CLEANED FILE ----------
cleaned_files = sorted(list(cleaned_data_dir.glob("cleaned_*.csv"))) # Use glob to find files

if not cleaned_files:
    print(f"ERROR: No files found matching 'cleaned_*.csv' in {cleaned_data_dir}")
    exit()

print(f"Found {len(cleaned_files)} cleaned data files. Processing...")

for file_path in cleaned_files:
    file_name = file_path.name
    # Extract system name, e.g., "data_sys_1" from "cleaned_data_sys_1.csv"
    sys_name = file_name.replace("cleaned_", "").replace(".csv", "")
    print(f"  -> Processing {sys_name}...")

    try:
        # Load cleaned data
        df = pd.read_csv(file_path, dtype=dtype_spec_read, low_memory=False)

        # --- Ensure Timestamp is datetime and sorted ---
        # (Should be done during cleaning, but good to double-check)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
        df = df.dropna(subset=['Timestamp']) # Drop rows if timestamp invalid
        df = df.sort_values('Timestamp').reset_index(drop=True)
        if df.empty:
            print(f"    WARNING: {sys_name} is empty after timestamp check. Skipping.")
            continue

        # --- Calculate Engineered Features ---
        # 3. Battery Power (Power_Battery)
        df['Power_Battery'] = df['U_Battery'] * df['I_Battery']

        # 4. C-Rate (C_Rate)
        df['C_Rate'] = df['I_Battery'] / NOMINAL_CAPACITY_Ah

        # 5. Mean Cell Voltage (V_Cell_Mean)
        df['V_Cell_Mean'] = df[cell_voltage_cols].mean(axis=1)

        # 6. Voltage imbalance (V_Cell_Diff)
        df['V_Cell_Diff'] = df[cell_voltage_cols].max(axis=1) - df[cell_voltage_cols].min(axis=1)

        # 7. Mean Balancing Current (I_Balance_Mean)
        df['I_Balance_Mean'] = df[cell_balance_cols].mean(axis=1)

        # 8. Absolute Mean Balancing Current (I_Balance_AbsMean)
        df['I_Balance_AbsMean'] = df[cell_balance_cols].abs().mean(axis=1)

        # 9. Mean Temperature (Temp_Mean)
        df['Temp_Mean'] = df[temp_cols].mean(axis=1)

        # 10. Temperature Spread (Temp_Diff)
        df['Temp_Diff'] = df[temp_cols].max(axis=1) - df[temp_cols].min(axis=1)

        # --- Select and Reorder Final Columns ---
        # Check if all FINAL_COLUMNS exist before selecting
        missing_final_cols = [col for col in FINAL_COLUMNS if col not in df.columns]
        if missing_final_cols:
            print(f"    ERROR: Missing expected columns after feature engineering for {sys_name}: {missing_final_cols}. Skipping file.")
            continue

        df_features = df[FINAL_COLUMNS]

        # --- Handle potential NaNs introduced by row-wise operations (like mean/max on rows with NaNs) ---
        # Simple fillna(0) might be acceptable, or use ffill/bfill if appropriate
        if df_features.isnull().sum().sum() > 0:
             print(f"    WARNING: NaNs found after feature engineering in {sys_name}. Applying ffill/bfill.")
             df_features = df_features.ffill().bfill()
             # Final check
             if df_features.isnull().sum().sum() > 0:
                 print(f"    ERROR: NaNs remain after fill for {sys_name}. Skipping file.")
                 continue


        # --- Save the features file ---
        output_path = output_features_dir / f"features_{sys_name}.csv"
        # Save with float_format to control precision and potentially file size
        df_features.to_csv(output_path, index=False, float_format='%.6f')
        print(f"    ✅ Features saved: {output_path}")

        del df, df_features # Free memory
        gc.collect()

    except FileNotFoundError:
        print(f"    ERROR: File not found {file_path}. Skipping.")
    except KeyError as e:
        print(f"    ERROR: Missing expected column in {file_name} for feature calculation: {e}. Skipping file.")
        import traceback
        traceback.print_exc()
    except Exception as e:
        print(f"    ERROR processing {file_name}: {e}. Skipping file.")
        import traceback
        traceback.print_exc()


print("\nFeature Engineering complete!")
print(f"Output files saved in: {output_features_dir.resolve()}")