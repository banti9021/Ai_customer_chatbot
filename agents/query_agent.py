class QueryAgent:
    def understand(self, query: str) -> dict:
        query = query.lower()

        intent = {
            "battery": False,
            "sentiment": False,
            "rag": False
        }

        battery_keywords = ["battery", "health", "charge", "drain", "backup"]
        sentiment_keywords = ["review", "sentiment", "opinion", "rating", "feel"]
        rag_keywords = ["explain", "what is", "how does", "why", "define"]

        if any(word in query for word in battery_keywords):
            intent["battery"] = True

        if any(word in query for word in sentiment_keywords):
            intent["sentiment"] = True

        if any(word in query for word in rag_keywords):
            intent["rag"] = True

        return intent
