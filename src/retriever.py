from sklearn.metrics.pairwise import cosine_similarity
from src.preprocess import clean_text

class Retriever:
    def __init__(self, df, vectorizer):
        self.df = df
        self.vectorizer = vectorizer
        self.X = vectorizer.transform(df['clean_text'])

    def get_reviews(self, query, top_n=20):
        query_clean = clean_text(query)
        query_vec = self.vectorizer.transform([query_clean])

        similarities = cosine_similarity(query_vec, self.X)
        top_indices = similarities[0].argsort()[-top_n:]

        return self.df.iloc[top_indices]['Text'].tolist()