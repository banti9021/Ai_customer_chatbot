from agents.query_agent import QueryAgent
from agents.rag_agent import RAGAgent
from agents.sentiment_agent import SentimentAgent
from agents.smart_agent import MLAgent

class AIPipeline:
    def __init__(self):
        # -------- Query Agent --------
        self.query_agent = QueryAgent()

        # -------- RAG Agent --------
        battery_kb = r"E:\New folder (12)\ai_customer_intelligence\data\battery_health_knowledge.csv"
        review_kb = r"E:\New folder (12)\ai_customer_intelligence\data\iphone_reviews_knowledge.csv"
        self.rag_agent = RAGAgent(battery_kb, review_kb)

        # -------- Sentiment Agent --------
        iphone_csv = r"E:\New folder (12)\ai_customer_intelligence\data\iphone.csv"
        self.sentiment_agent = SentimentAgent(iphone_csv)

        # -------- ML Battery Agent --------
        features_csv = r"E:\New folder (12)\ai_customer_intelligence\data\smartphone_battery_features.csv"
        targets_csv = r"E:\New folder (12)\ai_customer_intelligence\data\smartphone_battery_targets.csv"
        self.ml_agent = MLAgent(
            features_path=features_csv,
            targets_path=targets_csv,
            output_dir=r"E:\New folder (12)\ai_customer_intelligence\output"
        )

        print("✅ AI Pipeline initialized successfully")

    def run(self, query, extra_input=None):
        intent = self.query_agent.understand(query)

        # -------- Battery ML --------
        if intent.get("battery", False):
            # Use run_all() to ensure numeric_df is set and EDA plots are generated
            self.ml_agent.run_all()
            return {"Battery": "Battery health model trained successfully. Check output plots."}

        # -------- Sentiment --------
        if intent.get("sentiment", False):
            prediction = self.sentiment_agent.predict([extra_input])
            return {"Sentiment": prediction[0]}

        # -------- RAG --------
        if intent.get("rag", False):
            return {"RAG": self.rag_agent.generate_answer(query)}

        return {"Response": "Sorry, I could not understand your query."}
