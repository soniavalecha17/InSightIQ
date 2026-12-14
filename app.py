import streamlit as st
import pandas as pd
import numpy as np
import os
import logging
import re
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from groq import Groq

# Import Phase 1 Analytics modules
from analytics.loader import DatasetLoader
from analytics.profiler import DatasetProfiler
from analytics.cleaner import DataCleaner
from analytics.statistics import StatisticalAnalyzer
from analytics.insights import InsightGenerator

# Phase 2A/2B Imports
from analytics.ai_analyst import AIAnalyst
from analytics.query_engine import QueryEngine

# Scikit-Learn Imports for AutoML Engine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger(__name__)

# Page Configuration
st.set_page_config(
    page_title="InsightIQ | Data Intelligence Platform",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# PHASE 3.2: INSIGHT ENGINE (Fact-backed Narratives & Correlation Analysis)
# ==========================================
class InsightEngine:
    """
    Dataset-independent InsightEngine implementing a strict 3-layer architecture:
    1. Deterministic Pandas calculations, column role classification, and correlation analysis.
    2. Pre-formatted verified facts & sample sizes.
    3. Groq narrative synthesis with regex post-processing decimal cleanup.
    """
    def __init__(self, df: pd.DataFrame, api_key: str = None):
        self.df = df.copy()
        self.df.columns = [str(c).strip() for c in self.df.columns]
        self.client = None
        # Safely handle Groq initialization to prevent failures when GROQ_API_KEY is missing or invalid
        groq_key = api_key or os.getenv("GROQ_API_KEY")
        if groq_key:
            try:
                self.client = Groq(api_key=groq_key)
            except Exception as e:
                logger.warning(f"Could not initialize Groq client: {e}")
        self.model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    def normalize_binary(self, series: pd.Series) -> tuple[pd.Series, str]:
        """Robustly normalize binary columns and document the explicit mapping used."""
        non_null = series.dropna()
        if non_null.empty:
            return pd.Series(index=series.index, dtype="Int64"), "Empty column"

        mapping = {
            "yes": 1, "no": 0,
            "true": 1, "false": 0,
            "1": 1, "0": 0,
            "cancelled": 1, "canceled": 1,
            "not cancelled": 0, "not canceled": 0,
            "active": 1, "inactive": 0,
            "pass": 1, "passed": 1,
            "fail": 0, "failed": 0
        }
        
        if pd.api.types.is_bool_dtype(series):
            return series.astype("Int64"), "Boolean (True=1, False=0)"
        if pd.api.types.is_numeric_dtype(series):
            if non_null.isin([0, 1, 0.0, 1.0]).all():
                return series.astype("Int64"), "Numeric (1 / 0)"
        
        mapped = (
            series.astype("string")
            .str.strip()
            .str.lower()
            .map(mapping)
        )
        return mapped.astype("Int64"), "Mapped text labels (1 / 0)"

    def detect_column_roles(self) -> dict:
        """Refined column role classifier using column name context and safe thresholds."""
        column_types = {}
        total_count = len(self.df)
        
        for col in self.df.columns:
            series = self.df[col]
            non_null_series = series.dropna()
            unique_count = non_null_series.nunique()
            unique_ratio = unique_count / total_count if total_count > 0 else 0
            col_lower = col.lower()
            
            # Identifier detection: Explicit keyword check without small-dataset limitation
            id_keywords = ["_id", "id_", "identifier", "uuid", "guid", "customer_no", "user_no", "serial"]
            if any(kw in col_lower for kw in id_keywords):
                column_types[col] = "identifier"
                continue
            elif unique_ratio >= 0.95 and not pd.api.types.is_numeric_dtype(series) and total_count > 20:
                column_types[col] = "identifier"
                continue

            # Date detection
            is_date_type = pd.api.types.is_datetime64_any_dtype(series)
            if not is_date_type and ("date" in col_lower or "time" in col_lower) and "lead_time" not in col_lower:
                try:
                    parsed = pd.to_datetime(non_null_series.head(50), errors='coerce')
                    if parsed.notna().mean() >= 0.8:
                        is_date_type = True
                except Exception:
                    is_date_type = False
            
            if is_date_type:
                column_types[col] = "date"
                continue

            # Binary detection
            if unique_count == 2:
                normalized, _ = self.normalize_binary(non_null_series)
                if not non_null_series.empty and normalized.notna().all() and normalized.nunique() == 2:
                    column_types[col] = "binary"
                    continue

            # Numerical vs Categorical
            if pd.api.types.is_numeric_dtype(series):
                categorical_keywords = ["rating", "rank", "level", "code", "grade", "priority", "class", "category"]
                if any(keyword in col_lower for keyword in categorical_keywords):
                    column_types[col] = "categorical"
                else:
                    column_types[col] = "numerical"
            else:
                column_types[col] = "categorical"
                
        return column_types

    def select_best_categorical_column(self, column_roles: dict) -> str:
        """Select a useful categorical column for group comparisons."""
        categorical_cols = [col for col, role in column_roles.items() if role == "categorical"]
        if not categorical_cols:
            return None
        
        preferred_keywords = ["category", "segment", "type", "status", "region", "department", "product", "group", "class", "channel"]
        discouraged_keywords = ["customer", "user", "email", "phone", "address", "name", "uuid", "identifier"]
        best_col, best_score = None, float("-inf")
        
        for col in categorical_cols:
            unique_count = self.df[col].nunique(dropna=True)
            col_lower = col.lower()
            score = 0
            if 2 <= unique_count <= 20: score += 10
            elif 21 <= unique_count <= 50: score += 5
            elif unique_count > 50: score -= 10
                
            if any(pk in col_lower for pk in preferred_keywords): score += 15
            if any(dk in col_lower for dk in discouraged_keywords): score -= 20
                
            if score > best_score:
                best_score, best_col = score, col
        return best_col

    def select_best_continuous_numerical_column(self, column_roles: dict) -> str:
        """Selects a continuous numerical column for outlier/distribution analysis, avoiding binary flags."""
        numerical_cols = [col for col, role in column_roles.items() if role == "numerical"]
        if not numerical_cols:
            return None
            
        preferred_keywords = ["lead_time", "adr", "price", "amount", "cost", "sales", "revenue", "quantity", "score", "days", "waiting"]
        best_col, best_score = None, float("-inf")
        
        for col in numerical_cols:
            col_lower = col.lower()
            series = pd.to_numeric(self.df[col], errors="coerce").dropna()
            if series.nunique() <= 2:
                continue
                
            score = 0
            if any(pk in col_lower for pk in preferred_keywords): score += 20
            score += min(series.nunique(), 10)
            
            if score > best_score:
                best_score, best_col = score, col
        return best_col

    def analyze_category_comparisons(self, column_roles: dict) -> dict:
        """Evaluates binary and numerical columns across a primary grouping category."""
        primary_cat = self.select_best_categorical_column(column_roles)
        binary_cols = [col for col, ctype in column_roles.items() if ctype == "binary"]
        numerical_cols = [col for col, ctype in column_roles.items() if ctype == "numerical"]

        comparisons = {}
        if not primary_cat:
            return comparisons

        binary_comparisons = {}
        for target_bin in binary_cols[:2]:
            norm_series, mapping_desc = self.normalize_binary(self.df[target_bin])
            temp_df = self.df.copy()
            temp_df["__norm_bin"] = norm_series
            
            grouped = temp_df.groupby(primary_cat)["__norm_bin"]
            group_rates = grouped.mean().mul(100).round(2)
            group_counts = grouped.count()
            
            combined_results = {}
            for grp, rate in group_rates.items():
                valid_cnt = int(group_counts.loc[grp])
                if valid_cnt > 0 and not pd.isna(rate):
                    combined_results[str(grp)] = {
                        "value_1_rate": f"{rate:.2f}%",
                        "valid_observation_count": valid_cnt
                    }
            
            if combined_results:
                all_rates = [float(v["value_1_rate"].replace("%", "")) for v in combined_results.values()]
                max_diff = round(max(all_rates) - min(all_rates), 2) if all_rates else 0.0
                sorted_res = dict(sorted(combined_results.items(), key=lambda item: float(item[1]["value_1_rate"].replace("%", "")), reverse=True)[:5])
                
                binary_comparisons[target_bin] = {
                    "group_column": primary_cat,
                    "target_column": target_bin,
                    "mapping_description": mapping_desc,
                    "max_rate_difference": f"{max_diff:.2f}%",
                    "results": sorted_res
                }
        
        if binary_comparisons:
            comparisons["binary_group_comparison"] = binary_comparisons

        num_comparisons = {}
        for target_num in numerical_cols[:2]:
            grouped = self.df.groupby(primary_cat)[target_num]
            group_means = grouped.mean().round(2)
            group_counts = grouped.count()
            
            combined_nums = {}
            for grp, mean_val in group_means.items():
                valid_cnt = int(group_counts.loc[grp])
                if valid_cnt > 0 and not pd.isna(mean_val):
                    combined_nums[str(grp)] = {
                        "mean_average": f"{mean_val:.2f}",
                        "valid_observation_count": valid_cnt
                    }
            
            if combined_nums:
                all_means = [float(v["mean_average"]) for v in combined_nums.values()]
                max_diff = round(max(all_means) - min(all_means), 2) if all_means else 0.0
                sorted_nums = dict(sorted(combined_nums.items(), key=lambda item: float(item[1]["mean_average"]), reverse=True)[:5])
                
                num_comparisons[target_num] = {
                    "group_column": primary_cat,
                    "max_mean_difference": f"{max_diff:.2f}",
                    "results": sorted_nums
                }
        
        if num_comparisons:
            comparisons["numerical_group_comparisons"] = num_comparisons

        return comparisons

    def analyze_correlations(self, column_roles: dict) -> dict:
        """Phase 3.2: Calculate Pearson correlation matrix, unrounded ranking, and pairwise observation counts."""
        numerical_cols = [col for col, ctype in column_roles.items() if ctype == "numerical" and self.df[col].nunique(dropna=True) > 2]

        correlation_data = {"matrix": {}, "strongest_positive": [], "strongest_negative": []}
        if len(numerical_cols) < 2:
            return correlation_data

        num_df = self.df[numerical_cols].select_dtypes(include="number")
        num_df = num_df.loc[:, num_df.nunique() > 1]
        if num_df.shape[1] < 2:
            return correlation_data

        corr_matrix_raw = num_df.corr(method="pearson")
        pairs = []
        cols = corr_matrix_raw.columns
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                col1, col2 = cols[i], cols[j]
                val = corr_matrix_raw.iloc[i, j]
                if pd.notna(val):
                    valid_obs = int(num_df[[col1, col2]].dropna().shape[0])
                    pairs.append((col1, col2, val, valid_obs))

        if pairs:
            pairs.sort(key=lambda x: x[2], reverse=True)
            pos_pairs = [p for p in pairs if p[2] > 0.3]
            neg_pairs = [p for p in pairs if p[2] < -0.3]
            neg_pairs.sort(key=lambda x: x[2])

            correlation_data["strongest_positive"] = [
                {"var1": p[0], "var2": p[1], "coefficient": f"{float(p[2]):.2f}", "valid_observations": p[3]}
                for p in pos_pairs[:3]
            ]
            correlation_data["strongest_negative"] = [
                {"var1": p[0], "var2": p[1], "coefficient": f"{float(p[2]):.2f}", "valid_observations": p[3]}
                for p in neg_pairs[:3]
            ]

        correlation_data["matrix"] = corr_matrix_raw.round(2).to_dict()
        return correlation_data

    def compute_deterministic_facts(self) -> dict:
        """Layer 1: Deterministic calculations mapped to insight categories with pre-formatted rounded strings."""
        rows, cols = self.df.shape
        total_cells = rows * cols
        column_roles = self.detect_column_roles()

        overview = {"rows": rows, "columns": cols, "total_cells": total_cells}
        total_missing = int(self.df.isna().sum().sum())
        missing_pct = f"{(total_missing / total_cells) * 100:.2f}%" if total_cells > 0 else "0.00%"
        
        column_completeness = []
        for col in self.df.columns:
            missing_cnt = int(self.df[col].isna().sum())
            missing_p = f"{(missing_cnt / rows) * 100:.2f}%" if rows > 0 else "0.00%"
            complete_p = f"{100.0 - float(missing_p.replace('%','')):.2f}%"
            column_completeness.append({
                "column": col,
                "missing_count": missing_cnt,
                "missing_percentage": missing_p,
                "complete_percentage": complete_p
            })
        
        sorted_completeness = sorted(column_completeness, key=lambda x: x["missing_count"], reverse=True)
        top_missing_details = [item for item in sorted_completeness if item["missing_count"] > 0][:5]

        constant_columns = [col for col in self.df.columns if self.df[col].nunique(dropna=False) <= 1]
        exact_dupes = int(self.df.duplicated().sum())

        data_quality = {
            "total_missing_cells": total_missing,
            "total_missing_percentage": missing_pct,
            "top_missing_columns": top_missing_details,
            "constant_columns": constant_columns,
            "exact_duplicate_rows": exact_dupes
        }

        primary_cat = self.select_best_categorical_column(column_roles)
        categorical_patterns = {}
        if primary_cat:
            vc = self.df[primary_cat].value_counts(dropna=True)
            if not vc.empty:
                categorical_patterns = {
                    "column": primary_cat,
                    "top_category": str(vc.index[0]),
                    "count": int(vc.iloc[0]),
                    "percentage": f"{(int(vc.iloc[0]) / rows) * 100:.2f}%" if rows > 0 else "0.00%",
                    "unique_categories": int(vc.count())
                }

        primary_num = self.select_best_continuous_numerical_column(column_roles)
        numerical_summaries, outlier_summaries = {}, {}
        
        if primary_num:
            series = pd.to_numeric(self.df[primary_num], errors="coerce").dropna()
            if len(series) > 0:
                numerical_summaries[primary_num] = {
                    "mean": f"{float(series.mean()):.2f}",
                    "median": f"{float(series.median()):.2f}",
                    "std": f"{float(series.std()):.2f}" if pd.notna(series.std()) else "None"
                }

                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    outliers = series[(series < (q1 - 1.5 * iqr)) | (series > (q3 + 1.5 * iqr))]
                    outlier_summaries[primary_num] = {
                        "method": "Interquartile Range (IQR)",
                        "count": int(outliers.count()),
                        "percentage": f"{(int(outliers.count()) / len(series)) * 100:.2f}%"
                    }
                else:
                    outlier_summaries[primary_num] = {"method": "IQR", "count": 0, "percentage": "0.00%", "note": "IQR is zero"}

        binary_cols = [col for col, role in column_roles.items() if role == "binary"]
        business_insights = {}
        for b_col in binary_cols:
            original_series = self.df[b_col]
            norm_series, mapping_desc = self.normalize_binary(original_series)
            norm_clean = norm_series.dropna()
            if len(norm_clean) == 0: continue
            pos_count = int((norm_clean == 1).sum())
            total_valid = len(norm_clean)
            
            business_insights[b_col] = {
                "mapping_description": mapping_desc,
                "positive_count": pos_count,
                "total_valid_records": total_valid,
                "value_1_rate_percentage": f"{(pos_count / total_valid) * 100:.2f}%",
                "median": f"{float(norm_clean.median()):.2f}"
            }

        category_comparisons = self.analyze_category_comparisons(column_roles)
        correlations = self.analyze_correlations(column_roles)

        return {
            "dataset_overview": overview,
            "data_quality": data_quality,
            "categorical_patterns": categorical_patterns,
            "numerical_summaries": numerical_summaries,
            "outlier_summaries": outlier_summaries,
            "business_insights": business_insights,
            "category_comparisons": category_comparisons,
            "correlations": correlations
        }

    def generate_insight_narratives(self, facts: dict) -> list:
        """Layer 3: Send pre-formatted facts to Groq with post-processing decimal cleanup."""
        prompt = f"""
        You are a senior data analyst. Based strictly on the following verified computational facts (which already have numbers pre-formatted to two decimal places), generate exactly 5 distinct professional insight cards corresponding to these exact category headers in sequential order:
        1. Dataset Overview
        2. Data Quality
        3. Categorical Patterns
        4. Numerical Analysis & Outliers
        5. Category Comparisons & Business Insights
        
        Verified Facts:
        {facts}

        Rules:
        - Strict Accuracy & Formatting: Use the exact pre-formatted numbers provided. Never expand numbers or percentages into long unformatted floating-point decimals.
        - Non-Causal Policy: Treat correlations strictly as linear associations, never claiming causation without supporting evidence.
        - Required Ordered Prefixes: Each card must start strictly with these prefixes in this exact order:
          1) '📊 Dataset Overview — '
          2) '📊 Data Quality — '
          3) '📊 Categorical Patterns — '
          4) '📊 Numerical Analysis & Outliers — '
          5) '📊 Category Comparisons & Business Insights — '
        """

        required_prefixes = [
            "📊 Dataset Overview —",
            "📊 Data Quality —",
            "📊 Categorical Patterns —",
            "📊 Numerical Analysis & Outliers —",
            "📊 Category Comparisons & Business Insights —"
        ]

        if self.client:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2
                )
                text = response.choices[0].message.content
                
                if text:
                    text = re.sub(r'\b\d+\.\d{3,}\b', lambda m: f"{float(m.group(0)):.2f}", text)
                    
                    lines = [line.strip() for line in text.splitlines() if line.strip()]
                    validated_cards = []
                    current_card = None

                    for line in lines:
                        line = line.lstrip("•-*0123456789. ").strip().replace("**", "").replace("__", "").replace("`", "").strip()
                        if line.startswith("💡 "): line = line[2:].strip()

                        matched_prefix = next((prefix for prefix in required_prefixes if line.startswith(prefix)), None)

                        if matched_prefix:
                            if current_card: validated_cards.append(current_card.strip())
                            current_card = line
                        elif current_card:
                            current_card += " " + line.strip()

                    if current_card: validated_cards.append(current_card.strip())

                    if len(validated_cards) == 5 and all(card.startswith(prefix) for card, prefix in zip(validated_cards, required_prefixes)):
                        return [f"💡 {card}" for card in validated_cards]

            except Exception as e:
                logger.exception("Groq API call failed")

        # Deterministic fallback narratives if Groq client is uninitialized or fails
        overview = facts.get("dataset_overview", {})
        quality = facts.get("data_quality", {})
        cat = facts.get("categorical_patterns", {})
        num = facts.get("numerical_summaries", {})
        outliers = facts.get("outlier_summaries", {})
        comp = facts.get("category_comparisons", {})
        corr = facts.get("correlations", {})
        
        top_miss = quality.get('top_missing_columns', [])
        missing_cols_str = ", ".join([f"{item['column']} ({item['missing_percentage']})" for item in top_miss]) if top_miss else "None"
        
        primary_num_key = list(num.keys())[0] if num else None
        if primary_num_key:
            num_stat = num[primary_num_key]
            outlier_stat = outliers.get(primary_num_key, {})
            num_text = f"Continuous variable '{primary_num_key}' has a mean of {num_stat['mean']}, median of {num_stat['median']}, and logged {outlier_stat.get('count', 0):,} IQR outliers ({outlier_stat.get('percentage', '0.00%')})."
        else:
            num_text = "No suitable continuous numerical columns available for statistical analysis."

        corr_parts = []
        strong_pos, strong_neg = corr.get("strongest_positive", []), corr.get("strongest_negative", [])
        if strong_pos: corr_parts.append(f"strongest positive linear association between '{strong_pos[0]['var1']}' and '{strong_pos[0]['var2']}' (r = {strong_pos[0]['coefficient']}, n = {strong_pos[0]['valid_observations']:,})")
        if strong_neg: corr_parts.append(f"strongest negative linear association between '{strong_neg[0]['var1']}' and '{strong_neg[0]['var2']}' (r = {strong_neg[0]['coefficient']}, n = {strong_neg[0]['valid_observations']:,})")
        corr_text = f" Pearson linear analysis shows {'; '.join(corr_parts)} (note: linear association is not causation)." if corr_parts else ""

        comparison_parts = []
        binary_comparisons = comp.get("binary_group_comparison", {})
        for target_column, bg in binary_comparisons.items():
            res_str = ", ".join([f"{group}: {values['value_1_rate']}" for group, values in list(bg["results"].items())[:3]])
            comparison_parts.append(f"Outcome rates for '{target_column}' across '{bg['group_column']}': {res_str}.")
            
        comp_text = " ".join(comparison_parts) if comparison_parts else "No suitable group comparisons available."
        cat_text = f"Leading category '{cat['top_category']}' in '{cat['column']}' appears {cat['count']:,} times ({cat['percentage']} of records)." if cat else "No suitable categorical column was available."

        return [
            f"💡 📊 Dataset Overview — The dataset contains {overview.get('rows', 0):,} rows and {overview.get('columns', 0)} columns ({overview.get('total_cells', 0):,} total cells).",
            f"💡 📊 Data Quality — Found {quality.get('total_missing_cells', 0):,} missing cells ({quality.get('total_missing_percentage')}), {quality.get('exact_duplicate_rows', 0):,} exact duplicate rows, and constant columns: {', '.join(quality.get('constant_columns', [])) or 'None'}. Missing columns: {missing_cols_str}.",
            f"💡 📊 Categorical Patterns — {cat_text}",
            f"💡 📊 Numerical Analysis & Outliers — {num_text}{corr_text}",
            f"💡 📊 Category Comparisons & Business Insights — {comp_text}"
        ]

def classify_column_role_simple(col, df):
    col_lower = col.lower().replace("_", " ").replace("-", " ").strip()
    series = df[col]
    n_total = len(df)
    n_unique = series.nunique(dropna=True)
    unique_ratio = n_unique / n_total if n_total > 0 else 0

    id_keywords = ["id", "identifier", "uuid", "key", "customer no", "user no", "serial no"]
    if any(kw in col_lower for kw in id_keywords) or unique_ratio >= 0.95: return "Identifier"

    date_keywords = ["date", "year", "time", "timestamp"]
    if any(kw in col_lower for kw in date_keywords) or pd.api.types.is_datetime64_any_dtype(series): return "Date/year"

    if pd.api.types.is_numeric_dtype(series):
        if n_unique == 2 and set(series.dropna().unique()).issubset({0, 1, 0.0, 1.0, True, False}):
            return "Binary categorical"
        return "Numeric measurement"

    return "Nominal categorical"

def get_column_roles_summary(df):
    return {col: classify_column_role_simple(col, df) for col in df.columns}

def get_filtered_numeric_cols(df):
    roles = get_column_roles_summary(df)
    return [col for col, role in roles.items() if role in ["Numeric measurement"]]

def get_dynamic_kpis(df):
    kpis = []
    roles = get_column_roles_summary(df)
    row_count = len(df)
    
    rec_label = "📋 TOTAL RECORDS"
    if any("customer" in c.lower() for c in df.columns): rec_label = "👥 TOTAL CUSTOMERS"
    elif any("passenger" in c.lower() for c in df.columns): rec_label = "📋 TOTAL PASSENGERS"
    elif any("student" in c.lower() for c in df.columns): rec_label = "🎓 TOTAL STUDENTS"
    elif any(k in c.lower() for c in df.columns for k in ["invoice", "transaction", "booking"]): rec_label = "🧾 TOTAL TRANSACTIONS"

    kpis.append({"label": rec_label, "value": f"{row_count:,}"})

    for col, role in roles.items():
        if role == "Numeric measurement":
            col_l = col.lower()
            if any(kw in col_l for kw in ["sales", "revenue", "amount", "price", "lead_time"]):
                if "lead_time" in col_l:
                    kpis.append({"label": "⏳ AVG LEAD TIME", "value": f"{df[col].mean():,.1f} days"})
                else:
                    kpis.append({"label": f"💰 TOTAL {col.replace('_', ' ').upper()}", "value": f"${df[col].sum():,.2f}"})
                break

    return kpis[:4]


def main():
    st.sidebar.markdown("### **INSIGHTIQ**")
    st.sidebar.markdown("AI-Powered Data Intelligence & AutoML Platform")
    st.sidebar.markdown("---")
    
    st.sidebar.markdown("📂 **DATASET**")
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    
    default_path = "data/sample.csv"
    df = None
    dataset_name = "No dataset selected"

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        dataset_name = uploaded_file.name
    elif os.path.exists(default_path):
        if st.sidebar.checkbox("Use default sample.csv", value=True):
            df = pd.read_csv(default_path)
            dataset_name = "sample.csv"

    if df is not None:
        current_df = st.session_state.get("cleaned_df", df)
        
        st.sidebar.markdown("---")
        st.sidebar.markdown("📄 **EXPORT**")
        
        profiler_temp = DatasetProfiler(current_df)
        profile_temp = profiler_temp.generate_profile()
        insight_engine_temp = InsightEngine(current_df)
        raw_facts_temp = insight_engine_temp.compute_deterministic_facts()
        insights_temp = insight_engine_temp.generate_insight_narratives(raw_facts_temp)
        
        report_content = f"""========================================
   INSIGHTIQ ANALYTICS REPORT
========================================
Dataset Name: {dataset_name}
Total Rows: {current_df.shape[0]:,}
Total Columns: {current_df.shape[1]}
Duplicate Rows: {profile_temp['duplicates']}

----------------------------------------
KEY INSIGHTS & FINDINGS:
----------------------------------------
"""
        for ins in insights_temp:
            report_content += f"{ins}\n"
        report_content += "\n========================================\nGenerated by InsightIQ Engine"

        st.sidebar.download_button(
            label="Download Report",
            data=report_content,
            file_name=f"InsightIQ_Report_{dataset_name.split('.')[0]}.txt",
            mime="text/plain"
        )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**About InsightIQ**")
    st.sidebar.markdown("InsightIQ is an advanced AI-powered data intelligence platform built to streamline analytics, AutoML modeling, and automated exploration.")

    st.title("📊 INSIGHTIQ")
    st.markdown("### **AI-Powered Data Intelligence & AutoML Platform**")
    st.markdown("Turn raw data into actionable insights and predictive models.")
    st.markdown("---")

    if df is not None:
        if "cleaned_df" not in st.session_state or dataset_name != st.session_state.get("current_dataset"):
            st.session_state.cleaned_df = df.copy()
            st.session_state.current_dataset = dataset_name
            st.session_state.chat_history = []

        active_df = st.session_state.cleaned_df
        profiler = DatasetProfiler(active_df)
        profile = profiler.generate_profile()
        
        rows, cols = active_df.shape
        total_cells = rows * cols
        total_missing = profile['quality_report']['Missing Values'].sum()
        missing_pct = (total_missing / total_cells) * 100 if total_cells > 0 else 0

        st.markdown(f"**Active Dataset:** `{dataset_name}`")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("ROWS", f"{rows:,}")
        col2.metric("COLUMNS", f"{cols}")
        col3.metric("MISSING", f"{missing_pct:.1f}%")
        col4.metric("DUPLICATES", f"{profile['duplicates']}")

        st.markdown("---")
        st.markdown("### 📊 DASHBOARD OVERVIEW")

        dynamic_kpis = get_dynamic_kpis(active_df)
        if dynamic_kpis:
            kpi_columns = st.columns(len(dynamic_kpis))
            for i, kpi in enumerate(dynamic_kpis):
                with kpi_columns[i]:
                    st.metric(kpi["label"], kpi["value"])

        st.markdown("---")

        # ==========================================
        # 9 ORGANIZED TABS (SHIFTED CORRECTLY)
        # ==========================================
        tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
            "📋 Dataset Preview", 
            "🧠 Dataset Intelligence",
            "🏷️ Column Roles",
            "🧹 Data Cleaning", 
            "📊 Statistics", 
            "📈 Visualizations", 
            "💡 Key Insights",
            "🤖 AI Data Analyst",
            "⚙️ AutoML Engine"
        ])

        with tab1:
            st.subheader("Dataset Preview (First 5 Rows)")
            st.dataframe(active_df.head(5), use_container_width=True)
            st.subheader("Data Quality Report")
            st.dataframe(profile['quality_report'], use_container_width=True)

        # TAB 2: DATASET INTELLIGENCE ENGINE (WITH OVERVIEW METRICS)
        with tab2:
            st.subheader("🧠 Dataset Intelligence Engine")
            st.markdown(
                "Automated domain interpretation, structural overview, "
                "column intelligence, and suggested analytical paths."
            )

            # Part A: Dataset Overview
            st.subheader("📊 Dataset Overview")
            overview_cols = st.columns(4)
            overview_cols[0].metric("Total Records", f"{len(active_df):,}")
            overview_cols[1].metric("Total Columns", f"{len(active_df.columns)}")

            missing_cells = int(active_df.isna().sum().sum())
            total_cells = active_df.size
            missing_pct = (
                missing_cells / total_cells * 100
                if total_cells > 0 else 0
            )

            overview_cols[2].metric("Missing Values", f"{missing_pct:.2f}%")
            overview_cols[3].metric("Duplicate Rows", f"{int(active_df.duplicated().sum()):,}")

            st.divider()

            # Part B: Dataset Understanding
            st.subheader("🧠 Understanding Your Dataset")
            understanding = profiler.infer_dataset_understanding()
            st.info(
                f"**Dataset Domain:** {understanding['domain']}\n\n"
                f"{understanding['summary']}\n\n"
                f"*Evidence: {understanding['evidence']}*"
            )

            st.divider()

            # Part C: Column Intelligence
            st.subheader("🔍 Column Intelligence")
            col_intel = profiler.get_column_intelligence()
            if col_intel:
                st.dataframe(
                    pd.DataFrame(col_intel),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No columns are available to analyze.")

            st.divider()

            # Part D: Suggested Analytical Questions
            st.subheader("💡 Recommended Analytical Questions")
            suggestions = profiler.suggest_analysis()
            if suggestions:
                for idx, question in enumerate(suggestions, 1):
                    st.markdown(f"**{idx}.** {question}")
            else:
                st.info("No analytical suggestions are available.")

        with tab3:
            st.subheader("🏷️ Semantic Column Role Inspector")
            roles_map = get_column_roles_summary(active_df)
            roles_df = pd.DataFrame(list(roles_map.items()), columns=["Column Name", "Detected Semantic Role"])
            st.dataframe(roles_df, use_container_width=True)

        with tab4:
            st.subheader("🧹 Dataset Cleaning Suite")
            cleaner = DataCleaner(active_df)
            missing_quality = profile['quality_report'][profile['quality_report']['Missing Values'] > 0]
            
            if not missing_quality.empty:
                selected_col = st.selectbox("Select column to fix missing values", missing_quality.index.tolist())
                strategy = st.selectbox("Choose cleaning strategy", ["-- Select Strategy --", "drop", "mean", "median", "mode"])
                if st.button("Apply Missing Value Strategy"):
                    if strategy != "-- Select Strategy --":
                        st.session_state.cleaned_df = cleaner.handle_missing_values(selected_col, strategy)
                        st.success(f"Applied '{strategy}' to '{selected_col}'!")
                        st.rerun()
            else:
                st.success("No missing values found!")

            if profile['duplicates'] > 0:
                if st.button("Remove Duplicates"):
                    st.session_state.cleaned_df = cleaner.remove_duplicates()
                    st.success("Duplicates removed!")
                    st.rerun()

            csv_data = st.session_state.cleaned_df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇ Download Cleaned CSV", data=csv_data, file_name=f"cleaned_{dataset_name}", mime="text/csv")

        with tab5:
            st.subheader("Automated Statistical Analysis")
            analyzer = StatisticalAnalyzer(active_df)
            num_stats = analyzer.compute_numerical_stats()
            if num_stats:
                st.dataframe(pd.DataFrame(num_stats).T, use_container_width=True)

        with tab6:
            st.subheader("📉 Automated Visualization Suite")
            num_cols = get_filtered_numeric_cols(active_df)
            if num_cols:
                col_choice = st.selectbox("Select Numerical Column for Distribution", num_cols)
                fig = px.histogram(active_df, x=col_choice, nbins=30, title=f"Distribution of {col_choice}")
                st.plotly_chart(fig, use_container_width=True)

        with tab7:
            st.subheader("💡 Automated Insight Generator")
            with st.spinner("Synthesizing fact-backed insights..."):
                try:
                    insight_engine = InsightEngine(active_df)
                    facts = insight_engine.compute_deterministic_facts()
                    insights = insight_engine.generate_insight_narratives(facts)
                    for insight in insights:
                        st.info(insight)
                except Exception as e:
                    st.error(f"Error generating insights: {e}")

        with tab8:
            st.subheader("🤖 AI DATA ANALYST")
            if "chat_history" not in st.session_state:
                st.session_state.chat_history = []

            ai_analyst = AIAnalyst()
            query_engine = QueryEngine(active_df)
            dataset_summary = query_engine.get_dataset_summary()

            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            user_question = st.chat_input("Ask InsightIQ anything about your dataset...")
            if user_question:
                st.session_state.chat_history.append({"role": "user", "content": user_question})
                with st.chat_message("user"): st.markdown(user_question)
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing..."):
                        instruction = ai_analyst.interpret_question(user_question, dataset_summary)
                        raw_result = query_engine.execute_query(instruction)
                        final_answer = ai_analyst.generate_natural_answer(user_question, raw_result, dataset_summary)
                        st.markdown(final_answer)
                st.session_state.chat_history.append({"role": "assistant", "content": final_answer})
                st.rerun()

        with tab9:
            st.subheader("⚙️ AutoML Modeling Engine")
            ml_task = st.selectbox("Select Machine Learning Task", ["Classification", "Regression", "Clustering"])
            roles = get_column_roles_summary(active_df)

            if ml_task in ["Classification", "Regression"]:
                valid_target_cols = [c for c, r in roles.items() if r != "Identifier"]
                if valid_target_cols:
                    target_col = st.selectbox("Select Target Column", valid_target_cols)
                    feature_cols = st.multiselect("Select Feature Columns", [c for c in valid_target_cols if c != target_col], default=[c for c in valid_target_cols if c != target_col][:4])

                    if st.button("🚀 Train Model"):
                        if feature_cols:
                            work_df = active_df[feature_cols + [target_col]].dropna()
                            if len(work_df) >= 5:
                                X = pd.get_dummies(work_df[feature_cols], drop_first=True)
                                y = work_df[target_col]
                                
                                # FIX: AutoML Encoding Order Bug Fix
                                if ml_task == "Classification":
                                    encoder = LabelEncoder()
                                    y = encoder.fit_transform(y)
                                    X_train, X_test, y_train, y_test = train_test_split(
                                        X, y, test_size=0.2, random_state=42
                                    )
                                    model = RandomForestClassifier(random_state=42)
                                    model.fit(X_train, y_train)
                                    predictions = model.predict(X_test)
                                    st.success(
                                        f"Accuracy: **{accuracy_score(y_test, predictions) * 100:.2f}%**"
                                    )
                                else:
                                    X_train, X_test, y_train, y_test = train_test_split(
                                        X, y, test_size=0.2, random_state=42
                                    )
                                    model = RandomForestRegressor(random_state=42)
                                    model.fit(X_train, y_train)
                                    predictions = model.predict(X_test)
                                    st.success(
                                        f"R² Score: **{r2_score(y_test, predictions):,.2f}**"
                                    )
                            else:
                                st.warning("Not enough valid rows after dropping missing values for model training.")
                else:
                    st.info("No valid non-identifier columns available to set as a target.")

            elif ml_task == "Clustering":
                num_cols_cluster = get_filtered_numeric_cols(active_df)
                if num_cols_cluster:
                    cluster_features = st.multiselect("Select Features for Clustering", num_cols_cluster, default=num_cols_cluster[:2] if len(num_cols_cluster) >= 2 else num_cols_cluster)
                    n_clusters = st.slider("Select K Clusters", 2, 10, 3)

                    if st.button("🚀 Run Clustering") and len(cluster_features) >= 2:
                        cluster_df = active_df[cluster_features].dropna()
                        if len(cluster_df) >= n_clusters:
                            scaled_data = StandardScaler().fit_transform(cluster_df)
                            cluster_df["Cluster"] = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(scaled_data)
                            st.plotly_chart(px.scatter(cluster_df, x=cluster_features[0], y=cluster_features[1], color=cluster_df["Cluster"].astype(str), title=f"KMeans (K={n_clusters})"), use_container_width=True)
                        else:
                            st.warning(f"Dataset has fewer valid rows ({len(cluster_df)}) than requested clusters ({n_clusters}).")
                else:
                    st.info("No numeric measurement columns available for clustering.")

if __name__ == "__main__":
    main()