import pandas as pd
import numpy as np

class DatasetProfiler:
    """
    Dataset Intelligence Profiler: Automates dataset overview, column intelligence,
    domain understanding, and context-aware analytical question generation.
    """
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        if not self.df.empty:
            self.df.columns = [str(c).strip() for c in self.df.columns]
        self.total_rows, self.total_cols = self.df.shape
        self.total_cells = self.total_rows * self.total_cols

    def generate_profile(self) -> dict:
        """Generate a complete structural and quality profile of the dataset."""
        if self.df.empty:
            return {
                "total_rows": 0,
                "total_columns": 0,
                "columns": [],
                "duplicates": 0,
                "quality_report": pd.DataFrame(),
                "numerical_stats": {},
                "unique_values": {}
            }

        total_rows = len(self.df)
        missing_counts = self.df.isnull().sum()
        missing_percentages = (missing_counts / total_rows) * 100 if total_rows > 0 else missing_counts * 0
        
        quality_df = pd.DataFrame({
            "Missing Values": missing_counts,
            "Missing Percentage (%)": missing_percentages.round(2),
            "Data Type": self.df.dtypes
        })

        profile = {
            "total_rows": total_rows,
            "total_columns": len(self.df.columns),
            "columns": list(self.df.columns),
            "duplicates": int(self.df.duplicated().sum()),
            "quality_report": quality_df,
            "numerical_stats": self.df.describe().to_dict(),
            "unique_values": self.df.nunique().to_dict()
        }
        
        return profile

    def classify_column_role(self, col: str) -> str:
        """Classifies column into identifier, date, binary, numerical, or categorical."""
        if self.df.empty or col not in self.df.columns:
            return "categorical"
            
        series = self.df[col]
        non_null = series.dropna()
        unique_count = non_null.nunique()
        unique_ratio = unique_count / self.total_rows if self.total_rows > 0 else 0
        col_lower = col.lower()

        # 1. Identifier check
        id_keywords = ["_id", "id_", "identifier", "uuid", "guid", "customer_no", "user_no", "serial"]
        if any(kw in col_lower for kw in id_keywords) and self.total_rows > 20:
            return "identifier"
        if unique_ratio >= 0.95 and not pd.api.types.is_numeric_dtype(series) and self.total_rows > 20:
            return "identifier"

        # 2. Date check
        if pd.api.types.is_datetime64_any_dtype(series):
            return "date"
        if ("date" in col_lower or "time" in col_lower) and "lead_time" not in col_lower:
            try:
                parsed = pd.to_datetime(non_null.head(50), errors='coerce')
                if parsed.notna().mean() >= 0.8:
                    return "date"
            except Exception:
                pass

        # 3. Binary check
        if unique_count == 2:
            vals = set(non_null.astype(str).str.lower().str.strip().unique())
            binary_sets = [
                {"yes", "no"}, {"true", "false"}, {"1", "0"},
                {"cancelled", "canceled", "not cancelled", "not canceled"},
                {"active", "inactive"}, {"pass", "fail"}, {"passed", "failed"}
            ]
            if any(vals.issubset(b_set) for b_set in binary_sets) or vals.issubset({"0", "1", "0.0", "1.0", 0, 1}):
                return "binary"

        # 4. Numerical vs Categorical
        if pd.api.types.is_numeric_dtype(series):
            cat_keywords = ["rating", "rank", "level", "code", "grade", "priority", "class", "category"]
            if any(kw in col_lower for kw in cat_keywords):
                return "categorical"
            return "numerical"
        
        return "categorical"

    def get_column_intelligence(self) -> list:
        """Part B — Column Intelligence table (Name, Detected Type, Explanation)."""
        if self.df.empty:
            return []

        column_details = []
        for col in self.df.columns:
            dtype = self.classify_column_role(col)
            series = self.df[col]
            non_null_count = series.dropna().count()
            unique_count = series.nunique(dropna=True)

            if dtype == "identifier":
                explanation = f"Unique identifier column with {unique_count:,} distinct values across records."
            elif dtype == "date":
                explanation = f"Temporal/date attribute capturing chronological timelines."
            elif dtype == "binary":
                explanation = f"Binary indicator with 2 distinct outcomes representing a categorical flag or state."
            elif dtype == "numerical":
                mean_val = series.mean() if (pd.api.types.is_numeric_dtype(series) and non_null_count > 0) else None
                mean_str = f" (mean: {mean_val:.2f})" if mean_val is not None and not pd.isna(mean_val) else ""
                explanation = f"Continuous numerical measurement{mean_str} across {non_null_count:,} valid observations."
            else:
                top_cat = series.mode()[0] if not series.mode().empty else "N/A"
                explanation = f"Categorical attribute with {unique_count} distinct categories (most frequent: '{top_cat}')."

            column_details.append({
                "column": col,
                "detected_type": dtype.capitalize(),
                "explanation": explanation
            })
        return column_details

    def infer_dataset_understanding(self) -> dict:
        """Part C — Dataset Understanding & Domain Inference."""
        if self.df.empty:
            return {
                "domain": "Empty Dataset",
                "summary": "The uploaded dataset contains zero rows or columns.",
                "evidence": "Dataset shape is (0, 0)."
            }

        cols_lower = [c.lower() for c in self.df.columns]
        
        hospitality_keywords = ["hotel", "adr", "lead_time", "reservation", "arrival", "market_segment", "deposit_type"]
        retail_keywords = ["price", "sales", "revenue", "quantity", "product", "inventory", "customer_id", "order"]
        education_keywords = ["student", "grade", "score", "attendance", "exam", "course", "gpa"]

        h_matches = sum(1 for kw in hospitality_keywords if any(kw in c for c in cols_lower))
        r_matches = sum(1 for kw in retail_keywords if any(kw in c for c in cols_lower))
        e_matches = sum(1 for kw in education_keywords if any(kw in c for c in cols_lower))

        if h_matches >= 2:
            domain = "Hospitality & Hotel Bookings"
            summary = "This dataset represents hotel reservations and booking management records, detailing customer behavior, lead times, room pricing (ADR), and cancellation metrics."
            evidence = f"Detected {h_matches} hospitality-specific structural markers including booking attributes and pricing metrics."
        elif r_matches >= 2:
            domain = "Retail & E-Commerce Commerce"
            summary = "This dataset captures retail transactions, product orders, pricing, and sales performance metrics."
            evidence = f"Detected {r_matches} retail and sales-specific attributes."
        elif e_matches >= 2:
            domain = "Education & Academic Performance"
            summary = "This dataset records student demographics, academic metrics, test scores, and performance indicators."
            evidence = f"Detected {e_matches} academic and educational evaluation attributes."
        else:
            domain = "General Tabular Data"
            summary = f"This is a general multi-attribute tabular dataset containing {self.total_rows:,} records and {self.total_cols} columns."
            evidence = "Classified based on general numerical and categorical feature distributions."

        return {
            "domain": domain,
            "summary": summary,
            "evidence": evidence
        }

    def suggest_analysis(self) -> list:
        """Part D — Context-Aware Suggested Analysis & Business Questions with safe non-causal phrasing."""
        if self.df.empty:
            return ["Upload a valid non-empty dataset to generate analytical suggestions."]

        cols_lower = [c.lower() for c in self.df.columns]
        suggestions = []

        has_cancellation = any("cancel" in c for c in cols_lower)
        has_lead_time = any("lead_time" in c for c in cols_lower)
        has_hotel = any("hotel" in c for c in cols_lower)
        has_price_revenue = any(kw in c for c in cols_lower for kw in ["price", "revenue", "adr", "amount", "sales"])
        has_category = any(self.classify_column_role(c) == "categorical" for c in self.df.columns)
        has_numeric = any(self.classify_column_role(c) == "numerical" for c in self.df.columns)

        if has_cancellation and has_hotel:
            suggestions.append("Compare cancellation rates across different hotel types or customer segments.")
        if has_cancellation and has_lead_time:
            # Non-causal wording updated as recommended
            suggestions.append("Analyze cancellation rates across different booking lead-time groups.")
        if has_price_revenue and has_category:
            suggestions.append("Analyze revenue or pricing distribution across product categories or market segments.")
        if has_numeric and has_category:
            suggestions.append("Examine numerical averages and statistical variance grouped by categorical attributes.")
        if not suggestions:
            suggestions.append("Perform data profiling, check missing value distributions, and explore frequency patterns among categorical columns.")
            suggestions.append("Examine descriptive statistical summaries for all continuous numerical variables.")

        return suggestions