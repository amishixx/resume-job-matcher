# 🎯 Smart Resume-to-Job Matcher

A lightweight Natural Language Processing (NLP) web tool that compares a candidate's resume (PDF) against any target Job Description to compute a match score and identify missing keywords.

🔗 **Live Demo:** [Click Here to View App](YOUR_STREAMLIT_APP_LINK)

## 🚀 Features
- **PDF Ingestion:** Extracts text dynamically from multi-page resumes.
- **TF-IDF & Cosine Similarity:** Computes mathematical alignment between resume content and job requirements.
- **Skill Gap Highlighting:** Surfaces high-frequency domain keywords present in the JD but missing from the resume.
- **Responsive UI:** Built with Streamlit for quick, clean browser interaction.

## 🛠 Tech Stack
- **Python**
- **Scikit-learn** (`TfidfVectorizer`, `cosine_similarity`)
- **PyPDF2** (PDF text extraction)
- **Streamlit** (UI & Cloud Deployment)

## 💻 Local Setup
1. Clone repository:
   ```bash
   git clone [https://github.com/YOUR_USERNAME/resume-job-matcher.git](https://github.com/YOUR_USERNAME/resume-job-matcher.git)
   cd resume-job-matcher
