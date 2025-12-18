import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class AssessmentRecommender:
    def __init__(self, catalogue_path):
        self.df = pd.read_csv(catalogue_path)
        self.df["combined_text"] = self.df["description"] + " " + self.df["skills"]

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.df["combined_text"]
        )

    def recommend(self, job_description, top_n=3):
        job_vector = self.vectorizer.transform([job_description])
        similarity_scores = cosine_similarity(
            job_vector, self.tfidf_matrix
        ).flatten()

        self.df["score"] = similarity_scores
        recommendations = self.df.sort_values(
            by="score", ascending=False
        ).head(top_n)

        return recommendations[
            ["assessment_name", "description", "score"]
        ]
