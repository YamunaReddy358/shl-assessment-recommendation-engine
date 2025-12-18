from recommender import AssessmentRecommender

engine = AssessmentRecommender("data/shl_catalogue.csv")

job_description = """
We are hiring a Data Scientist with strong Python skills,
experience in machine learning, and statistical analysis.
"""

results = engine.recommend(job_description)

print("Recommended Assessments:")
print(results)
