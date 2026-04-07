class AMLChatbotRouter:
    def __init__(self, rule_engine):
        self.engine = rule_engine

    def handle_message(self, user_message: str) -> str:
        msg = user_message.lower()
        
        # Local Offline Intent Matching (Simple if/elif)
        if any(word in msg for word in ["recall", "kpi", "fpr", "performance"]):
            return f"""📊 **Model Performance Report:**\n
- Recall: {self.engine.recall:.1%} ({self.engine.get_kpi_color('recall', self.engine.recall)})
- FPR: {self.engine.fpr:.1%} ({self.engine.get_kpi_color('fpr', self.engine.fpr)})"""
            
        elif any(word in msg for word in ["recommend", "action", "alert", "bipartite", "แนะนำ", "เตือน"]):
            alerts = self.engine.evaluate_all_rules()
            if not alerts:
                return "✅ ตอนนี้ประสิทธิภาพโมเดลอยู่ในเกณฑ์ปกติ ไม่มีข้อเสนอแนะเพิ่มเติมครับ"
                
            response = "📝 **System Recommendations:**\n"
            for alert in alerts:
                response += f"- **[{alert.status}]** {alert.rule_name}: {alert.message}\n"
            return response
            
        else:
            return "🤖 ผมคือ AML Assistant (Local Mock Mode) \nพิมพ์คำว่า 'KPI', 'Recall', หรือ 'Alert' เพื่อดูรายงานได้ทันทีครับ"
