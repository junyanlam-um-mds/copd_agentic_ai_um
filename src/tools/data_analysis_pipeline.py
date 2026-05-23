import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from smolagents import tool

# Ensure output directory exists
os.makedirs("output", exist_ok=True)


@tool
def full_dataset_analysis(file_path: str) -> str:
    """Performs a complete 4-stage dataset analysis pipeline:
    Stage 1 — Data Profiling (shape, types, missing values, unique counts, memory)
    Stage 2 — Cleaning Analysis (outlier detection, missing value handling, what was done and why)
    Stage 3 — EDA & Visualizations (correlation heatmap, distributions, scatter plots — saved as PNGs)
    Stage 4 — Model Recommendation (analyzes target, feature types, class balance, recommends suitable ML models)

    Use this tool when the user asks about dataset details, wants to understand their data,
    or asks something like "what is in this dataset", "analyze my data", "profile the data",
    "what model should I use", or "give me a full analysis".

    Args:
        file_path: The path to the CSV file to analyze.
    """
    try:
        if not os.path.exists(file_path):
            return f"Error: File '{file_path}' does not exist."

        df = pd.read_csv(file_path)
        sections = []

        # =====================================================================
        # STAGE 1 — DATA PROFILING
        # =====================================================================
        num_rows, num_cols = df.shape
        mem_usage = df.memory_usage(deep=True).sum()
        mem_mb = mem_usage / (1024 * 1024)

        num_df = df.select_dtypes(include=[np.number])
        cat_df = df.select_dtypes(exclude=[np.number])

        missing_total = df.isnull().sum().sum()
        missing_by_col = df.isnull().sum()
        cols_with_missing = missing_by_col[missing_by_col > 0]

        # Build column detail table
        col_table_rows = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            nulls = int(df[col].isnull().sum())
            null_pct = f"{nulls / num_rows * 100:.1f}%"
            uniq = int(df[col].nunique())
            col_table_rows.append(f"| `{col}` | {dtype} | {nulls} ({null_pct}) | {uniq} |")

        col_table = "| Column | Type | Missing | Unique |\n|--------|------|---------|--------|\n" + "\n".join(col_table_rows)

        stage1 = f"""## 📋 Stage 1 — Data Profiling

**Dataset Shape:** {num_rows:,} rows × {num_cols} columns
**Memory Usage:** {mem_mb:.2f} MB
**Numerical Features:** {len(num_df.columns)} — `{', '.join(num_df.columns[:10])}{'...' if len(num_df.columns) > 10 else ''}`
**Categorical Features:** {len(cat_df.columns)} — `{', '.join(cat_df.columns[:10])}{'...' if len(cat_df.columns) > 10 else ''}`
**Total Missing Values:** {missing_total:,} ({missing_total / (num_rows * num_cols) * 100:.2f}% of all cells)

### Column Details
{col_table}"""
        sections.append(stage1)

        # =====================================================================
        # STAGE 2 — CLEANING ANALYSIS
        # =====================================================================
        cleaning_actions = []
        issues_found = []

        # Check for duplicates
        dup_count = df.duplicated().sum()
        if dup_count > 0:
            issues_found.append(f"🔸 **{dup_count} duplicate rows** detected")
            cleaning_actions.append(f"- Removed {dup_count} duplicate rows to prevent data leakage")
            df = df.drop_duplicates()
        else:
            cleaning_actions.append("- ✅ No duplicate rows found")

        # Check for missing values
        if len(cols_with_missing) > 0:
            for col, cnt in cols_with_missing.items():
                pct = cnt / num_rows * 100
                if df[col].dtype in [np.float64, np.int64]:
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    cleaning_actions.append(
                        f"- `{col}`: Filled {cnt} missing values ({pct:.1f}%) with **median ({median_val:.2f})**"
                        f" — median is robust to outliers in clinical data"
                    )
                else:
                    mode_val = df[col].mode()[0] if not df[col].mode().empty else "Unknown"
                    df[col] = df[col].fillna(mode_val)
                    cleaning_actions.append(
                        f"- `{col}`: Filled {cnt} missing values ({pct:.1f}%) with **mode ('{mode_val}')**"
                        f" — most frequent category preserves distribution"
                    )
        else:
            cleaning_actions.append("- ✅ No missing values found — dataset is complete")

        # Outlier detection for key numeric columns
        outlier_report = []
        for col in num_df.columns[:10]:  # Check first 10 numeric columns
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            if outliers > 0:
                outlier_report.append(
                    f"- `{col}`: **{outliers}** outliers (range [{lower:.2f}, {upper:.2f}]) "
                    f"— kept for clinical relevance but flagged for review"
                )

        # BMI-specific medical guardrail
        if 'BMI' in df.columns:
            impossible_bmi = ((df['BMI'] <= 10) | (df['BMI'] >= 60)).sum()
            if impossible_bmi > 0:
                cleaning_actions.append(
                    f"- `BMI`: Removed {impossible_bmi} clinically impossible values (BMI ≤10 or ≥60)"
                )
                df = df[(df['BMI'] > 10) & (df['BMI'] < 60)]

        outlier_section = "\n".join(outlier_report) if outlier_report else "- ✅ No significant outliers detected via IQR method"

        stage2 = f"""## 🧹 Stage 2 — Data Cleaning Analysis

### Actions Performed
{chr(10).join(cleaning_actions)}

### Outlier Detection (IQR Method)
{outlier_section}

**Rows after cleaning:** {len(df):,} (from original {num_rows:,})"""
        sections.append(stage2)

        # =====================================================================
        # STAGE 3 — EDA & VISUALIZATIONS
        # =====================================================================
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        plot_messages = []

        # Recalculate numeric df after cleaning
        num_df_clean = df.select_dtypes(include=[np.number])

        # 3a. Correlation Heatmap
        if len(num_df_clean.columns) > 1:
            fig, ax = plt.subplots(figsize=(12, 10))
            corr = num_df_clean.corr()
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, annot=True, cmap="coolwarm", fmt=".2f",
                        linewidths=0.5, cbar=True, ax=ax,
                        annot_kws={"size": 8})
            ax.set_title("Clinical Feature Correlation Matrix", fontsize=14, fontweight='bold', pad=15)
            plt.tight_layout()
            plt.savefig("output/correlation_heatmap.png", dpi=150)
            plt.close()
            plot_messages.append("**Correlation Heatmap** — shows linear relationships between all numeric features:")
            plot_messages.append("[IMAGE:output/correlation_heatmap.png]")

            # Find strongest correlations
            strong_corr = []
            for i in range(len(corr.columns)):
                for j in range(i + 1, len(corr.columns)):
                    val = corr.iloc[i, j]
                    if abs(val) > 0.5:
                        strong_corr.append((corr.columns[i], corr.columns[j], val))
            if strong_corr:
                strong_corr.sort(key=lambda x: abs(x[2]), reverse=True)
                plot_messages.append("\n**Strongest correlations found:**")
                for c1, c2, v in strong_corr[:5]:
                    direction = "positive" if v > 0 else "negative"
                    plot_messages.append(f"- `{c1}` ↔ `{c2}`: **{v:.3f}** ({direction})")

        # 3b. Target / Severity Distribution
        sev_col = None
        for col in df.columns:
            if 'severity' in col.lower() or 'gold' in col.lower():
                sev_col = col
                break

        if sev_col:
            fig, ax = plt.subplots(figsize=(8, 5))
            order = sorted(df[sev_col].dropna().unique())
            colors = sns.color_palette("viridis", n_colors=len(order))
            sns.countplot(data=df, x=sev_col, order=order, palette=colors, ax=ax)
            for p in ax.patches:
                ax.annotate(f'{int(p.get_height())}',
                            (p.get_x() + p.get_width() / 2., p.get_height()),
                            ha='center', va='bottom', fontweight='bold', fontsize=10)
            ax.set_title(f"Patient Distribution by {sev_col}", fontsize=12, fontweight='bold', pad=12)
            ax.set_xlabel(sev_col, fontsize=10)
            ax.set_ylabel("Patient Count", fontsize=10)
            plt.tight_layout()
            plt.savefig("output/severity_distribution.png", dpi=150)
            plt.close()
            plot_messages.append(f"\n**Target Distribution (`{sev_col}`)** — shows class balance:")
            plot_messages.append("[IMAGE:output/severity_distribution.png]")

            # Class balance analysis
            vc = df[sev_col].value_counts()
            imbalance_ratio = vc.max() / vc.min() if vc.min() > 0 else float('inf')
            if imbalance_ratio > 3:
                plot_messages.append(f"⚠️ **Class imbalance detected** — ratio {imbalance_ratio:.1f}:1. Consider SMOTE or class weights.")
            else:
                plot_messages.append(f"✅ Classes are reasonably balanced (ratio {imbalance_ratio:.1f}:1)")
        else:
            # Fallback: distribution of first categorical column
            cat_df_clean = df.select_dtypes(exclude=[np.number])
            if len(cat_df_clean.columns) > 0:
                fallback_col = cat_df_clean.columns[0]
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.countplot(data=df, x=fallback_col, palette="viridis", ax=ax)
                ax.set_title(f"Distribution of {fallback_col}", fontsize=12, fontweight='bold', pad=12)
                plt.tight_layout()
                plt.savefig("output/severity_distribution.png", dpi=150)
                plt.close()
                plot_messages.append(f"\n**Distribution of `{fallback_col}`:**")
                plot_messages.append("[IMAGE:output/severity_distribution.png]")

        # 3c. Clinical Scatter Plot (FEV1 vs FVC)
        fev1_col = None
        fvc_col = None
        for col in df.columns:
            if 'fev1' in col.lower() and 'ratio' not in col.lower() and fev1_col is None:
                fev1_col = col
            if 'fvc' in col.lower() and 'ratio' not in col.lower() and fvc_col is None:
                fvc_col = col

        if fev1_col and fvc_col:
            fig, ax = plt.subplots(figsize=(8, 6))
            if sev_col:
                sns.scatterplot(data=df, x=fvc_col, y=fev1_col, hue=sev_col,
                                palette="deep", alpha=0.7, ax=ax)
            else:
                sns.scatterplot(data=df, x=fvc_col, y=fev1_col, alpha=0.7, ax=ax)
            ax.set_title(f"Lung Function: {fev1_col} vs {fvc_col}", fontsize=12, fontweight='bold', pad=12)
            plt.tight_layout()
            plt.savefig("output/fev1_fvc_scatter.png", dpi=150)
            plt.close()
            plot_messages.append(f"\n**Lung Function Relationship** (`{fev1_col}` vs `{fvc_col}`):")
            plot_messages.append("[IMAGE:output/fev1_fvc_scatter.png]")

        # 3d. Key statistics
        stat_lines = []
        for col_name, label in [('Age_Years', 'Age'), ('BMI', 'BMI'),
                                 ('FEV1_Percent_Predicted', 'FEV1 % Predicted'),
                                 ('Exacerbations_Per_Year', 'Exacerbations/Year')]:
            if col_name in df.columns:
                stat_lines.append(
                    f"- **{label}**: mean={df[col_name].mean():.1f}, "
                    f"median={df[col_name].median():.1f}, "
                    f"std={df[col_name].std():.1f}, "
                    f"range=[{df[col_name].min():.1f}, {df[col_name].max():.1f}]"
                )

        stats_section = "\n".join(stat_lines) if stat_lines else "- Key clinical columns not found; see the correlation matrix for numeric summaries."

        stage3 = f"""## 📊 Stage 3 — Exploratory Data Analysis (EDA)

### Key Clinical Statistics
{stats_section}

### Visualizations
{chr(10).join(plot_messages)}"""
        sections.append(stage3)

        # =====================================================================
        # STAGE 4 — MODEL RECOMMENDATION
        # =====================================================================
        recommendations = []

        # Detect potential target columns
        target_candidates = []
        for col in df.columns:
            if any(kw in col.lower() for kw in ['severity', 'gold', 'stage', 'outcome', 'diagnosis', 'class', 'label', 'target']):
                target_candidates.append(col)

        if not target_candidates:
            # Fallback: look for columns with few unique values
            for col in df.columns:
                if df[col].nunique() <= 10 and df[col].dtype in [np.int64, np.float64, object]:
                    target_candidates.append(col)

        target_analysis = ""
        if target_candidates:
            main_target = target_candidates[0]
            n_classes = df[main_target].nunique()
            target_analysis = f"**Detected target variable:** `{main_target}` ({n_classes} classes)"

            if n_classes == 2:
                recommendations.append(
                    "1. **Logistic Regression** — interpretable baseline for binary classification; "
                    "good for understanding feature coefficients in clinical context"
                )
                recommendations.append(
                    "2. **Random Forest Classifier** — handles non-linear relationships; "
                    "robust to outliers; provides feature importance rankings"
                )
                recommendations.append(
                    "3. **XGBoost / LightGBM** — gradient boosting often achieves best performance; "
                    "handles missing values natively"
                )
            elif n_classes <= 10:
                recommendations.append(
                    "1. **Random Forest Classifier** — excellent for multi-class with moderate classes; "
                    "handles mixed feature types well; provides feature importance"
                )
                recommendations.append(
                    "2. **Gradient Boosting (XGBoost/LightGBM)** — typically best accuracy for tabular data; "
                    "supports multi-class natively"
                )
                recommendations.append(
                    "3. **SVM with RBF kernel** — good for moderate-sized datasets; "
                    "effective decision boundaries for clinical classification"
                )
                if imbalance_ratio > 3 if sev_col else False:
                    recommendations.append(
                        "⚠️ **Note:** Due to class imbalance, use `class_weight='balanced'` "
                        "or apply SMOTE before training"
                    )
            else:
                recommendations.append(
                    "1. **Random Forest Regressor** — target has many unique values, suggesting a regression task; "
                    "robust and interpretable"
                )
                recommendations.append(
                    "2. **Gradient Boosting Regressor** — best performance for tabular regression"
                )
                recommendations.append(
                    "3. **Ridge/Lasso Regression** — if linear relationships are strong (check correlation matrix)"
                )
        else:
            target_analysis = "⚠️ No obvious target variable detected. Please specify which column you want to predict."
            recommendations.append(
                "- Upload context or specify a target column so I can recommend the best model"
            )

        # Dataset size advice
        if num_rows < 100:
            recommendations.append(
                "\n📏 **Small dataset warning** ({} rows): Use cross-validation (k=5 or k=10) "
                "instead of a single train/test split to get reliable estimates.".format(num_rows)
            )
        elif num_rows < 1000:
            recommendations.append(
                f"\n📏 **Moderate dataset** ({num_rows:,} rows): Standard 80/20 split with "
                "cross-validation is appropriate."
            )
        else:
            recommendations.append(
                f"\n📏 **Large dataset** ({num_rows:,} rows): Sufficient data for complex models. "
                "Consider a 70/15/15 train/val/test split."
            )

        stage4 = f"""## 🤖 Stage 4 — Model Recommendation

{target_analysis}

### Recommended Models (ranked by suitability)
{chr(10).join(recommendations)}

### Next Steps
To train a model, you can:
- Click **🤖 Train Predictive Model** in the sidebar
- Or ask me: *"Train a model to predict [target_column]"*"""
        sections.append(stage4)

        # =====================================================================
        # COMBINE ALL STAGES
        # =====================================================================
        full_report = f"""# 🔬 Full Dataset Analysis Report

> Analysis pipeline completed for `{os.path.basename(file_path)}`

{chr(10).join(sections)}

---
*Analysis complete. All visualizations have been saved to the `output/` directory.*"""

        return full_report

    except Exception as e:
        return f"Error in full dataset analysis: {e}"
