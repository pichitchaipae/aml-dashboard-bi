# ml/rule_engine.py
from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class RuleResult:
    rule_name: str
    status: str # 'GREEN', 'YELLOW', 'RED'
    message: str
    priority: str # 'HIGH', 'MEDIUM', 'LOW'

import streamlit as st
import pandas as pd

@st.cache_data(show_spinner=False)
def load_alert_data(parquet_path: str) -> pd.DataFrame:
    import os
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
        # Backward/forward-compatible aliases for dashboard logic.
        if 'Risk Score' not in df.columns and 'risk_score' in df.columns:
            df['Risk Score'] = df['risk_score']
        if 'Is Laundering' not in df.columns and 'true_label' in df.columns:
            df['Is Laundering'] = df['true_label']
        return df
    return pd.DataFrame({'transaction_id': [], 'true_label': [], 'predicted_prob': [], 'risk_score': [], 'flagged': [], 'Risk Score': [], 'Is Laundering': []})

class AMLRuleEngine:
    def __init__(self):
        self.df = pd.DataFrame({'transaction_id': [], 'true_label': [], 'predicted_prob': [], 'risk_score': [], 'flagged': [], 'Risk Score': [], 'Is Laundering': []})
        self.recall = 0.0
        self.fpr = 0.0
        self.flagged_rate = 0.0
        self.precision = 0.0
        self.pattern_recalls = {'CYCLE': 0.80, 'BIPARTITE': 0.78, 'FAN_IN': 0.90}
        
    def update_threshold(self, threshold: float):
        if self.df.empty:
            return

        if 'Risk Score' not in self.df.columns and 'risk_score' in self.df.columns:
            self.df['Risk Score'] = self.df['risk_score']
        if 'Is Laundering' not in self.df.columns and 'true_label' in self.df.columns:
            self.df['Is Laundering'] = self.df['true_label']

        if 'Risk Score' not in self.df.columns or 'Is Laundering' not in self.df.columns:
            self.recall = 0.0
            self.fpr = 0.0
            self.flagged_rate = 0.0
            self.precision = 0.0
            return

        scores = self.df['Risk Score']
        labels = self.df['Is Laundering']
        
        flagged = scores >= threshold
        is_laundering = labels == 1
        
        tp = (flagged & is_laundering).sum()
        fp = (flagged & ~is_laundering).sum()
        fn = (~flagged & is_laundering).sum()
        tn = (~flagged & ~is_laundering).sum()
        
        total_p = tp + fn
        total_n = fp + tn
        total_txn = len(self.df)
        flagged_count = flagged.sum()
        
        self.recall = float(tp / total_p) if total_p > 0 else 0.0
        self.fpr = float(fp / total_n) if total_n > 0 else 0.0
        self.flagged_rate = float(flagged_count / total_txn) if total_txn > 0 else 0.0
        self.precision = float(tp / flagged_count) if flagged_count > 0 else 0.0

    def evaluate_all_rules(self) -> List[RuleResult]:
        alerts = []
        
        # Rule 1: Recall Alert (FATF Target >= 85%)
        if self.recall < 0.80:
            alerts.append(RuleResult("Recall", "RED", "Detection rate ต่ำกว่า 80% (วิกฤต) แนะนำให้ลด Threshold ด่วน", "HIGH"))
        elif self.recall < 0.85:
            alerts.append(RuleResult("Recall", "YELLOW", "Detection rate ต่ำกว่าเกณฑ์ FATF (85%) พิจารณาลด Threshold", "MEDIUM"))

        # Rule 2: FPR Alert (Target <= 20%)
        if self.fpr > 0.20:
            alerts.append(RuleResult("FPR", "RED", "False positive เกินเกณฑ์ 20% เพิ่ม Threshold เพื่อลด Workload", "HIGH"))
        elif self.fpr > 0.15:
            alerts.append(RuleResult("FPR", "YELLOW", "False positive เริ่มสูง (15-20%) เฝ้าระวังภาระงาน", "MEDIUM"))

        # Rule 3: Workload Warning (Target <= 15%)
        if self.flagged_rate > 0.15:
            alerts.append(RuleResult("Workload", "YELLOW", "Compliance team อาจรับภาระไม่ไหว พิจารณาเพิ่ม Threshold หรือเพิ่มทีม", "MEDIUM"))

        # Rule 4: Pattern Gap (Target >= 80% per pattern)
        for pattern, rec in self.pattern_recalls.items():
            if rec < 0.80:
                alerts.append(RuleResult("Pattern Gap", "RED" if rec < 0.70 else "YELLOW", 
                                         f"{pattern} recall ({rec:.0%}) ต่ำกว่าเกณฑ์ พิจารณาเพิ่ม Graph features", "MEDIUM"))

        # Rule 6: Precision Warning
        if self.precision < 0.01:
            alerts.append(RuleResult("Precision", "RED", "Alert quality ต่ำมาก (ทุก 100 alerts มี laundering จริง < 1)", "LOW"))

        # Sort alerts by priority
        priority_map = {"HIGH": 1, "MEDIUM": 2, "LOW": 3}
        alerts.sort(key=lambda x: priority_map.get(x.priority, 4))
        
        return alerts

    def get_kpi_color(self, kpi_name: str, value: float) -> str:
        """Helper for Dashboard to get status color"""
        if kpi_name == "recall":
            return "🟢" if value >= 0.85 else "🟡" if value >= 0.80 else "🔴"
        elif kpi_name == "fpr":
            return "🟢" if value <= 0.15 else "🟡" if value <= 0.20 else "🔴"
        elif kpi_name == "flagged_rate":
            return "🟢" if value <= 0.10 else "🟡" if value <= 0.15 else "🔴"
        return "⚪"
