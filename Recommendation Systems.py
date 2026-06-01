import os
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def generate_default_dataset(filepath):
    data = {
        "Role": [
            "Frontend Engineer",
            "Backend Engineer",
            "Data Scientist",
            "DevOps Engineer",
            "Mobile Developer",
            "Security Specialist"
        ],
        "Skills": [
            "javascript typescript react html css web frontend nextjs tailwind",
            "python django flask postgresql sql docker backend restful api gRPC",
            "python pandas numpy scikit-learn machine learning deep learning sql r data stats",
            "docker kubernetes aws terraform ci/cd linux bash jenkins cloud devops",
            "swift kotlin flutter react native ios android mobile java objective-c",
            "cybersecurity penetration testing cryptography firewalls network security owasp linux"
        ]
    }
    df = pd.DataFrame(data)
    df.to_csv(filepath, index=False)

def ingest_user_skills():
    while True:
        try:
            user_input = input("Enter a minimum of 3 skills/interests (comma or space separated): ")
            clean_input = user_input.replace(",", " ")
            skills = [s.strip().lower() for s in clean_input.split() if s.strip()]
            if len(skills) >= 3:
                return skills
            print("Error: Please provide at least 3 skills.")
        except (KeyboardInterrupt, SystemExit):
            sys.exit(0)

def recommend_roles(user_skills, dataset_path="raw_skills.csv"):
    if not os.path.exists(dataset_path):
        generate_default_dataset(dataset_path)
    df = pd.read_csv(dataset_path)
    df["Skills"] = df["Skills"].fillna("")
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df["Skills"])
    user_query = " ".join(user_skills)
    user_vector = vectorizer.transform([user_query])
    if user_vector.nnz == 0:
        return [("Full Stack AI Engineer (Trending Fallback)", 0.0)]
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()
    recommendations = []
    for idx, score in enumerate(similarity_scores):
        recommendations.append((df.iloc[idx]["Role"], float(score)))
    recommendations.sort(key=lambda x: x[1], reverse=True)
    return recommendations[:3]

if __name__ == "__main__":
    skills = ingest_user_skills()
    results = recommend_roles(skills)
    
    print("\nRecommended Roles:")
    for role, score in results:
        bar_length = 30
        filled_length = int(bar_length * score)
        bar = '█' * filled_length + '-' * (bar_length - filled_length)
        percentage = score * 100
        
        print(f"{role:<25} |{bar}| {percentage:>5.1f}%")