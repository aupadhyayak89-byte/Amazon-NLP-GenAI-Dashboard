from src.llm import ask_llm

class Chatbot:
    def __init__(self, retriever):
        self.retriever = retriever

    def ask(self, query):
        reviews = self.retriever.get_reviews(query)
        context = "\n".join(reviews)
        return ask_llm(context, query)