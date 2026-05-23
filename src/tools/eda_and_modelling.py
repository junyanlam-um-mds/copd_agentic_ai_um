import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
import matplotlib.pyplot as plt
import seaborn as sns
from smolagents import tool
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, classification_report, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import joblib

# Ensure output directory exists
os.makedirs("output", exist_ok=True)

@tool
def analyze_and_visualize_data(file_path: str) -> str:
    """Performs Exploratory Data Analysis (EDA) on the dataset.
    Generates summary statistics, checks for missing values, and creates 
    visualizations (correlation heatmap and distribution plots) saved in the 'output' directory.

    Args:
        file_path: The path to the CSV file containing the data.
    """
    try:
        if not os.path.exists(file_path):
            return f"Error: File '{file_path}' does not exist."
            
        df = pd.read_csv(file_path)
        
        # Basic Info
        num_rows, num_cols = df.shape
        missing_values = df.isnull().sum().sum()
        missing_by_col = df.isnull().sum()
        cols_with_missing = missing_by_col[missing_by_col > 0]
        
        # Missing values summary
        missing_summary = ""
        if len(cols_with_missing) > 0:
            missing_summary = "\n**Missing Values by Column:**\n"
            for col, val in cols_with_missing.items():
                missing_summary += f"- `{col}`: {val} missing ({val/num_rows*100:.1f}%)\n"
        else:
            missing_summary = "\nNo missing values detected!\n"
            
        # Numerical stats
        num_df = df.select_dtypes(include=[np.number])
        cat_df = df.select_dtypes(exclude=[np.number])
        
        # Visualizations
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        
        # 1. Correlation Heatmap
        if len(num_df.columns) > 1:
            plt.figure(figsize=(12, 10))
            corr = num_df.corr()
            sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, cbar=True)
            plt.title("Correlation Heatmap of Clinical Features", fontsize=14, fontweight='bold', pad=15)
            plt.tight_layout()
            plt.savefig("output/correlation_heatmap.png", dpi=150)
            plt.close()
            heatmap_msg = "\n- Correlation Heatmap saved as `output/correlation_heatmap.png`"
        else:
            heatmap_msg = "\n- Heatmap could not be generated (less than 2 numerical columns)"
            
        # 2. Target/Severity Distribution Plot
        sev_col = None
        for col in df.columns:
            if 'severity' in col.lower() or 'gold' in col.lower():
                sev_col = col
                break
                
        if sev_col:
            plt.figure(figsize=(8, 5))
            sns.countplot(data=df, x=sev_col, palette="viridis", order=df[sev_col].value_counts().index)
            plt.title(f"Patient Distribution by {sev_col}", fontsize=12, fontweight='bold', pad=12)
            plt.xlabel(sev_col, fontsize=10)
            plt.ylabel("Patient Count", fontsize=10)
            plt.tight_layout()
            plt.savefig("output/severity_distribution.png", dpi=150)
            plt.close()
            dist_msg = f"\n- Severity Distribution saved as `output/severity_distribution.png`"
        else:
            # Fallback: plot distribution of first categorical column
            if len(cat_df.columns) > 0:
                fallback_col = cat_df.columns[0]
                plt.figure(figsize=(8, 5))
                sns.countplot(data=df, x=fallback_col, palette="viridis")
                plt.title(f"Distribution of {fallback_col}", fontsize=12, fontweight='bold', pad=12)
                plt.tight_layout()
                plt.savefig("output/severity_distribution.png", dpi=150)
                plt.close()
                dist_msg = f"\n- Distribution plot of `{fallback_col}` saved as `output/severity_distribution.png`"
            else:
                dist_msg = ""
                
        # 3. Clinical Relationships (e.g. FEV1 vs FVC)
        fev1_col = None
        fvc_col = None
        for col in df.columns:
            if 'fev1' in col.lower():
                fev1_col = col
            if 'fvc' in col.lower() and 'ratio' not in col.lower():
                fvc_col = col
                
        if fev1_col and fvc_col:
            plt.figure(figsize=(8, 6))
            if sev_col:
                sns.scatterplot(data=df, x=fvc_col, y=fev1_col, hue=sev_col, palette="deep", alpha=0.8)
            else:
                sns.scatterplot(data=df, x=fvc_col, y=fev1_col, alpha=0.8)
            plt.title(f"Lung Function Relationship: {fev1_col} vs {fvc_col}", fontsize=12, fontweight='bold', pad=12)
            plt.tight_layout()
            plt.savefig("output/fev1_fvc_scatter.png", dpi=150)
            plt.close()
            scatter_msg = f"\n- Lung Function Scatter Plot saved as `output/fev1_fvc_scatter.png`"
        else:
            scatter_msg = ""
            
        summary = f"""### 📊 Exploratory Data Analysis (EDA) Summary

**Dataset Dimensions:**
- Total Patients (Rows): **{num_rows}**
- Total Features (Columns): **{num_cols}**

**Feature Breakdown:**
- Numerical Features ({len(num_df.columns)}): `{', '.join(num_df.columns)}`
- Categorical Features ({len(cat_df.columns)}): `{', '.join(cat_df.columns)}`
{missing_summary}
**Key Statistical Insights:**
- Average Age: **{df['Age_Years'].mean():.1f} years** (Range: {df['Age_Years'].min():.1f} - {df['Age_Years'].max():.1f})
- Average BMI: **{df['BMI'].mean():.1f}** (Range: {df['BMI'].min():.1f} - {df['BMI'].max():.1f})
- FEV1 % Predicted mean: **{df['FEV1_Percent_Predicted'].mean():.1f}%**
- Average Exacerbations/Year: **{df['Exacerbations_Per_Year'].mean():.1f}**

**Generated Visualizations:**{heatmap_msg}{dist_msg}{scatter_msg}

*Visualizations are loaded and ready in the dashboard tab!*"""
        return summary
    except Exception as e:
        return f"Error performing EDA: {e}"

@tool
def train_predictive_model(file_path: str, target_column: str) -> str:
    """Trains a predictive machine learning model to predict a target variable
    (e.g., 'COPD_Severity_GOLD' or 'Hospitalisations_Count') using the dataset.
    It preprocesses the data, trains a model (Random Forest),
    evaluates its performance (Accuracy, F1-score, or MSE/R2), saves the model file,
    and returns a summary of the metrics and feature importances.

    Args:
        file_path: The path to the CSV file containing the data.
        target_column: The name of the target column to predict.
    """
    try:
        if not os.path.exists(file_path):
            return f"Error: File '{file_path}' does not exist."
            
        df = pd.read_csv(file_path)
        
        if target_column not in df.columns:
            available_cols = ", ".join([f"`{c}`" for c in df.columns])
            return f"Error: Target column '{target_column}' not found. Available columns are: {available_cols}"
            
        # 1. Clean and Drop identifiers
        df_model = df.copy()
        id_cols = [col for col in df_model.columns if 'id' in col.lower() or 'date' in col.lower() or 'hospital_name' in col.lower()]
        df_model = df_model.drop(columns=id_cols, errors='ignore')
        
        # 2. Missing Value Imputation
        for col in df_model.columns:
            if df_model[col].dtype in [np.float64, np.int64]:
                df_model[col] = df_model[col].fillna(df_model[col].median())
            else:
                df_model[col] = df_model[col].fillna(df_model[col].mode()[0] if not df_model[col].mode().empty else "Unknown")
                
        # 3. Categorical encoding
        label_encoders = {}
        for col in df_model.columns:
            if col != target_column and df_model[col].dtype not in [np.float64, np.int64]:
                le = LabelEncoder()
                df_model[col] = le.fit_transform(df_model[col].astype(str))
                label_encoders[col] = le
                
        # 4. Separate X and y
        X = df_model.drop(columns=[target_column])
        y = df_model[target_column]
        
        # 5. Detect task type
        is_classification = True
        if y.dtype in [np.float64, np.int64] and len(y.unique()) > 10:
            is_classification = False
            
        # Encode target if classification and non-numeric
        target_encoder = None
        if is_classification and y.dtype not in [np.float64, np.int64]:
            target_encoder = LabelEncoder()
            y = target_encoder.fit_transform(y.astype(str))
            
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        if is_classification:
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Metrics
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='macro')
            
            # Label names if encoded
            if target_encoder:
                target_names = [str(c) for c in target_encoder.classes_]
                clf_report = classification_report(y_test, y_pred, target_names=target_names)
            else:
                clf_report = classification_report(y_test, y_pred)
                
            metrics_summary = f"""**Task Type:** Multi-class Classification
- **Accuracy:** **{acc*100:.2f}%**
- **Macro F1-Score:** **{f1*100:.2f}%**

**Classification Report:**
```
{clf_report}
```"""
        else:
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            
            metrics_summary = f"""**Task Type:** Regression
- **Mean Squared Error (MSE):** **{mse:.4f}**
- **Root Mean Squared Error (RMSE):** **{rmse:.4f}**
- **R-squared ($R^2$):** **{r2:.4f}**"""
            
        # Save model
        joblib.dump({
            "model": model,
            "features": list(X.columns),
            "label_encoders": label_encoders,
            "target_encoder": target_encoder,
            "is_classification": is_classification,
            "target_column": target_column
        }, "output/trained_model.joblib")
        
        # Feature Importances
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        plt.figure(figsize=(10, 6))
        # Top 10 features
        top_n = min(10, len(X.columns))
        top_indices = indices[:top_n]
        top_features = [X.columns[i] for i in top_indices]
        top_importances = importances[top_indices]
        
        sns.barplot(x=top_importances, y=top_features, palette="mako")
        plt.title(f"Top Feature Importances for predicting '{target_column}'", fontsize=12, fontweight='bold', pad=12)
        plt.xlabel("Importance Score")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig("output/feature_importances.png", dpi=150)
        plt.close()
        
        importance_list = ""
        for rank, idx in enumerate(top_indices, 1):
            importance_list += f"{rank}. **{X.columns[idx]}**: {importances[idx]:.4f}\n"
            
        summary = f"""### 🤖 Predictive Modeling Report

Successfully trained a **Random Forest Predictive Model** to predict `{target_column}`.

{metrics_summary}

**Top Features Driving Predictions:**
{importance_list}
- Saved trained model bundle to `output/trained_model.joblib`.
- Feature importance chart saved as `output/feature_importances.png`.

*Model evaluation is complete and visual metrics are updated!*"""
        return summary
    except Exception as e:
        return f"Error training model: {e}"
