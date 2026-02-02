import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RAGAgent:
    def __init__(self, battery_kb_path, review_kb_path):
        # Load knowledge bases
        df_battery = pd.read_csv(r"E:\New folder (12)\ai_customer_intelligence\data\battery_health_knowledge.csv")
        df_reviews = pd.read_csv(r"E:\New folder (12)\ai_customer_intelligence\data\iphone_reviews_knowledge.csv")

        # Combine both knowledge sources
        self.data = pd.concat([df_battery, df_reviews], ignore_index=True)

        # Vectorize content
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_vectors = self.vectorizer.fit_transform(
            self.data["content"]
        )

        print(f"✅ RAG loaded with {len(self.data)} documents")

    def retrieve(self, query, top_k=3):
        query_vec = self.vectorizer.transform([query])
        similarity = cosine_similarity(query_vec, self.doc_vectors).flatten()

        top_indices = similarity.argsort()[-top_k:][::-1]
        results = self.data.iloc[top_indices]["content"].tolist()

        return results

    def generate_answer(self, query):
        docs = self.retrieve(query)
        answer = " ".join(docs)
        return f"📚 Based on documents:\n{answer}"
