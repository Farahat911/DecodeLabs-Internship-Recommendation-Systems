# Tech Stack Recommender Engine

An advanced Content-Based Filtering recommendation system built as **Project 3** for the DecodeLabs Artificial Intelligence Internship. This engine bridges the gap between raw user skills and optimal career paths using robust mathematical similarity modeling.

## 🚀 System Architecture & Features

* **Content-Based Filtering:** Focuses exclusively on mapping user preferences directly to the intrinsic properties of job roles, completely independent of other users' behavior.
* **Vector Mapping (TF-IDF):** Transforms qualitative textual data into numerical arrays. Uses Term Frequency-Inverse Document Frequency (TF-IDF) to mathematically penalize generic, high-frequency words and heavily weight highly specific, descriptive technical tags.
* **Cosine Similarity Engine:** Replaces flawed Euclidean distance metrics with Cosine Similarity, measuring the exact mathematical angle (orientation) between the user's skill vector and the dataset's role vectors to determine precise alignment.
* **Cold Start Fallback:** Implements a strategic bypass mechanism for "User Cold Starts." If a user inputs entirely unrecognized terminology (resulting in a zero-vector), the system seamlessly defaults to a trending fallback role.
* **4-Step Pipeline:** Strictly adheres to an industrial Input-Process-Output (IPO) model:
  1. **Ingestion:** Captures multi-dimensional user state.
  2. **Scoring:** Executes similarity math across the dataset.
  3. **Sorting:** Organizes vectors in descending order.
  4. **Filtering:** Truncates to a "Top-N" (Top 3) list to prevent choice overload.
* **Dynamic CLI UI:** Features a custom-built dynamic progress bar visualization for alignment scores.

## 🛠️ Tech Stack

* **Language:** Python 3
* **Machine Learning & Math:** scikit-learn (`TfidfVectorizer`, `cosine_similarity`)
* **Data Processing:** pandas

## 📂 Project Structure

├── recommender.py
├── raw_skills.csv (Auto-generated fallback dataset)
└── README.md

## ⚙️ Usage Instructions

1. **Clone the repository:**
   git clone <your-repository-url>
   cd DecodeLabs-Internship/Project_3

2. **Install dependencies:**
   pip install scikit-learn pandas

3. **Run the application:**
   python recommender.py

4. **Interact:** Provide a minimum of 3 technical skills or interests (e.g., `python machine learning sql`). The engine will calculate the vector alignment and output the top 3 recommended tech stacks with a visual match percentage.

## 📝 License

This project was developed for the DecodeLabs Industrial Training Kit (Batch 2026).
