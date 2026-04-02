import sys
import os
import re
import json
import csv
import numpy as np
import difflib
from unittest.mock import MagicMock

# 1. Mock problematic modules to ensure script runs in any environment
sys.modules["flask"] = MagicMock()
sys.modules["flask_cors"] = MagicMock()
sys.modules["langchain_ollama"] = MagicMock()

# 2. Add root directory to path to import sementic
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(BASE_DIR)

import sementic

# 3. Suppress LLM rewriting to isolate semantic search performance
sementic.rewrite_query_with_llm = lambda x: x

def get_mandatory_filters_for_indicator(ind_code):
    """Returns the names of the 4 mandatory filters (Year, Sector, Gender, State) actually present for an indicator."""
    ind_filters = [f for f in sementic.FILTERS if f["parent"] == ind_code]
    found = set()
    for f in ind_filters:
        if f["filter_name"].lower() in ["year", "sector", "gender", "state", "state/ut"]:
            found.add(f["filter_name"])
    return found


def full_predict_pipeline(query, raw_query=None):
    """Replicate the FULL predict() logic from sementic.py including:
    - Deterministic dataset resolver
    - Dataset-scoped search when dataset is confirmed
    - Fallback expansions
    - Dominance hierarchy
    - Full filter pipeline with essential filter safety net
    """
    if raw_query is None:
        raw_query = query
    q = query
    _raw_lower = raw_query.lower().strip()

    # --- Step 1: Deterministic dataset resolver ---
    confirmed_ds = sementic._deterministic_dataset_resolve(q)

    # --- Step 2: Fallback expansions (mirror predict route) ---
    dataset_expansions = {
        r'\bplfs\b': "Periodic Labour Force Survey",
        r'\basuse\b': "Annual Survey of Unincorporated Sector Enterprises",
        r'\basi\b': "Annual Survey of Industries",
        r'\btus\b': "Time Use Survey",
        r'\bgender\b': "Gender Statistics",
        r'\baishe\b': "All India Survey on Higher Education",
        r'\bnss77\b': "NSS 77th Round AIDIS",
        r'\bnss78\b': "NSS 78th Round Domestic Tourism",
        r'\besi\b': "Energy Statistics India",
        r'\bcpialrl\b': "Consumer Price Index for Agricultural and Rural Labourers",
        r'\bhces\b': "Household Consumption Expenditure Survey",
        r'\benvstat\b': "Environment Statistics India",
        r'\bnfhs\b': "National Family Health Survey",
        r'\bec4\b': "4th Economic Census",
        r'\bec5\b': "5th Economic Census",
        r'\bec6\b': "6th Economic Census",
        r'\biip\b': "Index of Industrial Production",
        r'\bwpi\b': "Wholesale Price Index",
        r'\bcpi\b': "Consumer Price Index",
        r'\bnas\b': "National Accounts Statistics",
        r'\brbi\b': "Reserve Bank of India Banking Statistics",
        r'\bnss79c?\b': "Comprehensive Annual Modular Survey CAMS",
        r'\budise\b': "Unified District Information System for Education Plus"
    }
    for pat, exp in dataset_expansions.items():
        if re.search(pat, q.lower()) and exp.lower() not in q.lower():
            q = f"{q} {exp}"

    # --- Step 3: Search ---
    if confirmed_ds:
        top_results = sementic._search_within_dataset(q, confirmed_ds, top_k=3)
    else:
        top_results = sementic.search_indicators(q, raw_query=raw_query)

    if not top_results:
        return None, []

    # --- Step 4: Filter pipeline ---
    pred_ind = top_results[0]
    related_filters = [f for f in sementic.FILTERS if f["parent"] == pred_ind["code"]]
    grouped = {}
    for f in related_filters:
        grouped.setdefault(f["filter_name"], []).append(f)

    best_filters = []
    for fname, opts in grouped.items():
        best_opt = sementic.select_best_filter_option(q, fname, opts, sementic.cross_encoder)
        best_filters.append({"filter_name": fname, "option": best_opt["option"]})

    best_filters = sementic.ensure_required_filters_present(
        best_filters, pred_ind["parent"], grouped, q, sementic.cross_encoder
    )
    best_filters = sementic.ensure_all_essential_filters_present(
        best_filters, pred_ind["parent"], grouped
    )

    return pred_ind, best_filters


def evaluate_accuracy():
    results = []
    total = len(sementic.INDICATORS)
    print(f"[INFO] Starting accuracy audit for {total} indicators...")

    for i, ind in enumerate(sementic.INDICATORS):
        if i % 100 == 0:
            print(f"[PROGRESS] Evaluated {i}/{total} indicators...")

        actual_ds = ind["parent"]
        ind_name = ind["name"]
        ind_code = ind["code"]
        
        query = f"{ind_name} {actual_ds}"
        
        pred_ind, best_filters_list = full_predict_pipeline(query)
        
        if pred_ind is None:
            results.append([ind_name, actual_ds, 0, 0, 0, 0, "No Result", "No Result"])
            continue
            
        pred_ds = pred_ind["parent"]
        
        # 1. Dataset Accuracy
        ds_acc = 1.0 if pred_ds == actual_ds else 0.0
        if not ds_acc and actual_ds == "CPI2" and pred_ds == "CPI":
            ds_acc = 1.0
            
        # 2. Indicator Accuracy
        ind_acc = 1.0 if pred_ind["name"].lower() == ind_name.lower() else 0.0
        
        # 3. Filter Accuracy (Mandatory 4: Year, Sector, Gender, State)
        expected_filters = get_mandatory_filters_for_indicator(ind_code)
        pred_filter_names = {f["filter_name"] for f in best_filters_list}
        
        if expected_filters:
            match_count = sum(1 for ef in expected_filters if any(ef.lower() in pf.lower() for pf in pred_filter_names))
            filter_acc = match_count / len(expected_filters)
        else:
            filter_acc = 1.0
            
        # 4. Essential Filter Accuracy
        essential_list = sementic.ESSENTIAL_FILTERS_BY_DATASET.get(actual_ds, [])
        if essential_list:
            ess_match = sum(1 for ef in essential_list if any(ef.lower() in pf.lower() for pf in pred_filter_names))
            essential_acc = ess_match / len(essential_list)
        else:
            essential_acc = 1.0
            
        results.append([
            ind_name, 
            actual_ds, 
            ds_acc * 100, 
            ind_acc * 100, 
            filter_acc * 100, 
            essential_acc * 100,
            pred_ds,
            pred_ind["name"]
        ])

    return results

def main():
    output_file = os.path.join(BASE_DIR, "data", "accuracy_audit_results.csv")
    headers = [
        "Product Name", "Actual Dataset", "Dataset Accuracy (%)", 
        "Indicator Accuracy (%)", "Filter Accuracy (%)", 
        "Essential Filter Accuracy (%)", "Predicted Dataset", "Predicted Indicator"
    ]
    
    audit_data = evaluate_accuracy()
    
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(audit_data)
        
    print(f"\n[SUCCESS] Audit complete! Results saved to: {output_file}")
    
    # Per-dataset summary
    from collections import defaultdict
    ds_results = defaultdict(list)
    for r in audit_data:
        ds_results[r[1]].append(r)
    
    print("\n" + "=" * 85)
    print("PRODUCT-WISE ACCURACY REPORT (GOLDEN RULE VERIFICATION)")
    print("=" * 85)
    print(f"| {'Product':<10} | {'Total':<6} | {'Dataset(%)':<12} | {'Indicator(%)':<14} | {'Filter(%)':<11} | {'Essential(%)':<14} |")
    print("-" * 85)
    
    for ds_name in ds_results:
        rows = ds_results[ds_name]
        n = len(rows)
        avg_ds = sum(r[2] for r in rows) / n
        avg_ind = sum(r[3] for r in rows) / n
        avg_fil = sum(r[4] for r in rows) / n
        avg_ess = sum(r[5] for r in rows) / n
        print(f"| {ds_name:<10} | {n:<6} | {avg_ds:<12.2f} | {avg_ind:<14.2f} | {avg_fil:<11.2f} | {avg_ess:<14.2f} |")
    
    print("-" * 85)
    
    # Global averages
    avg_ds = np.mean([r[2] for r in audit_data])
    avg_ind = np.mean([r[3] for r in audit_data])
    avg_fil = np.mean([r[4] for r in audit_data])
    avg_ess = np.mean([r[5] for r in audit_data])
    
    print(f"| {'OVERALL':<10} | {len(audit_data):<6} | {avg_ds:<12.2f} | {avg_ind:<14.2f} | {avg_fil:<11.2f} | {avg_ess:<14.2f} |")
    print("=" * 85)
    
    print(f"\nGLOBAL AGGREGATE SCORES:")
    print(f"Dataset Accuracy:   {avg_ds:.2f}%")
    print(f"Indicator Accuracy: {avg_ind:.2f}%")
    print(f"Filter Accuracy:    {avg_fil:.2f}%")
    print(f"Essential Filter:   {avg_ess:.2f}%")

if __name__ == "__main__":
    main()
