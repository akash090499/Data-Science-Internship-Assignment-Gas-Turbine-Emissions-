# ==========================================
# 1. IMPORTS & DISPLAY SETTINGS
# ==========================================
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pd.set_option('display.max_columns', None)
print("Libraries imported successfully.")

# ==========================================
# 2. DATA LOADING & TIMESTAMP PARSING
# ==========================================
# Replace 'gt_full.csv' with your actual filename in the VS Code workspace
df = pd.read_csv('gt_full.csv')

print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
df.info()

# Parse DATE once and check for parsing failures
df['DATE'] = pd.to_datetime(df['DATE'], format='%d-%m-%Y %H:%M', errors='coerce')
invalid_dates = df['DATE'].isnull().sum()
if invalid_dates > 0:
    print(f"Warning: {invalid_dates} rows had invalid dates and will be dropped.")
    df = df.dropna(subset=['DATE'])

# Sort chronologically and check duplicates / sampling intervals
df = df.sort_values('DATE').reset_index(drop=True)
print("Duplicate records:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)

df['Time_Difference'] = df['DATE'].diff()
print("\nMost common recording interval:", df['Time_Difference'].mode()[0])
print(f"Date range: {df['DATE'].min()} to {df['DATE'].max()}")

# ==========================================
# 3. MISSING VALUE HANDLING & FEATURE ENGINEERING
# ==========================================
features = ['AT', 'AP', 'AH', 'AFDP', 'GTEP', 'TIT', 'TAT', 'CDP', 'TEY']
targets = ['CO', 'NOX']

print("\nMissing value percentage:")
print((df[features + targets].isnull().sum() / len(df)) * 100)

# NEVER impute target variables (CO, NOX) — drop rows where targets are missing
df = df.dropna(subset=targets).reset_index(drop=True)

# Thermodynamic Feature Engineering: Temperature drop across turbine
df['Turbine_Temp_Drop'] = df['TIT'] - df['TAT']
features_extended = features + ['Turbine_Temp_Drop']

# ==========================================
# 4. EXPLORATORY DATA ANALYSIS (DRY / LOOPED)
# ==========================================
def detect_iqr_outliers(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    outlier_count = ((data[column] < lower) | (data[column] > upper)).sum()
    print(f"{column:5s} | IQR Outliers: {outlier_count:5d} ({outlier_count/len(data)*100:.2f}%) | Bounds: [{lower:.2f}, {upper:.2f}]")

print("\n--- Outlier Summary (Retained as physical operating transients) ---")
for col in ['CO', 'NOX', 'TIT', 'TEY']:
    detect_iqr_outliers(df, col)

# Combined Boxplots & Histograms
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for i, col in enumerate(['CO', 'NOX', 'TIT', 'TEY']):
    sns.boxplot(y=df[col], ax=axes[0, i], color='skyblue')
    axes[0, i].set_title(f"{col} Boxplot")
    sns.histplot(df[col], bins=30, kde=True, ax=axes[1, i], color='salmon')
    axes[1, i].set_title(f"{col} Distribution")
plt.tight_layout()
plt.show()

# Correlation Heatmap
plt.figure(figsize=(11, 8))
sns.heatmap(df[features_extended + targets].corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Feature & Target Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================
# 5. CHRONOLOGICAL TRAIN / VAL / TEST SPLIT
# ==========================================
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = df.iloc[:train_end].copy()
val_df = df.iloc[train_end:val_end].copy()
test_df = df.iloc[val_end:].copy()

X_train, X_val, X_test = train_df[features_extended], val_df[features_extended], test_df[features_extended]

print(f"\nTrain: {len(train_df)} ({train_df['DATE'].min()} to {train_df['DATE'].max()})")
print(f"Val  : {len(val_df)} ({val_df['DATE'].min()} to {val_df['DATE'].max()})")
print(f"Test : {len(test_df)} ({test_df['DATE'].min()} to {test_df['DATE'].max()})")

# ==========================================
# 6. MODEL DEVELOPMENT & VALIDATION
# ==========================================
def evaluate_model(y_actual, y_pred):
    return {
        'MAE': round(mean_absolute_error(y_actual, y_pred), 4),
        'RMSE': round(np.sqrt(mean_squared_error(y_actual, y_pred)), 4),
        'R2': round(r2_score(y_actual, y_pred), 4)
    }

def build_models():
    return {
        'Linear (Ridge)': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('regressor', Ridge(alpha=1.0))
        ]),
        'Random Forest': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('regressor', RandomForestRegressor(
                n_estimators=200,
                max_depth=15,          # Prevents memorizing sensor noise
                min_samples_leaf=5,    # Smooths leaf predictions
                random_state=42,
                n_jobs=-1
            ))
        ])
    }

results_list = []
for target in targets:
    y_tr, y_va = train_df[target], val_df[target]
    for model_name, model in build_models().items():
        model.fit(X_train, y_tr)
        preds = model.predict(X_val)
        metrics = evaluate_model(y_va, preds)
        results_list.append({'Target': target, 'Model': model_name, **metrics})

comparison_df = pd.DataFrame(results_list)
print("\n--- Validation Set Performance ---")
print(comparison_df.to_string(index=False))

# ==========================================
# 7. FINAL TRAINING (TRAIN + VAL) & TEST EVALUATION
# ==========================================
X_train_val = pd.concat([X_train, X_val], axis=0)
final_models = {}

for target in targets:
    y_tr_va = pd.concat([train_df[target], val_df[target]], axis=0)
    y_te = test_df[target]
    
    # Train best model architecture (Random Forest) on combined Train + Val
    model = build_models()['Random Forest']
    model.fit(X_train_val, y_tr_va)
    final_models[target] = model
    
    test_preds = model.predict(X_test)
    print(f"\n=== FINAL TEST RESULTS: {target} ===")
    print(evaluate_model(y_te, test_preds))
    
    # Plot Actual vs Predicted
    plt.figure(figsize=(15, 5))
    plt.plot(test_df['DATE'], y_te.values, label=f'Actual {target}', alpha=0.8)
    plt.plot(test_df['DATE'], test_preds, label=f'Predicted {target}', alpha=0.8)
    plt.title(f'Test Set: Actual vs Predicted {target} Emissions')
    plt.xlabel('Date')
    plt.ylabel(f'{target} Concentration (mg/m³)')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# Save trained pipelines for deployment
joblib.dump(final_models['CO'], 'rf_co_model.joblib')
joblib.dump(final_models['NOX'], 'rf_nox_model.joblib')
print("\nModels saved successfully.")
