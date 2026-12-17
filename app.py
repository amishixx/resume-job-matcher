import streamlit as st
import PyPDF2
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(page_title="Universal Resume Matcher", page_icon="📄", layout="centered")

# Multi-field skills grouped by domain
DOMAIN_SKILLS = {
    "Tech & AI": {
        "python", "c", "c++", "java", "javascript", "typescript", "sql",
        "html", "css", "html/css", "react", "node.js", "flask", "django",
        "streamlit", "fastapi", "scikit-learn", "sklearn", "pandas", "numpy",
        "spacy", "nltk", "pytorch", "tensorflow", "huggingface", "tf-idf",
        "cosine similarity", "nlp", "natural language processing",
        "machine learning", "deep learning", "data structures", "algorithms",
        "oop", "object-oriented programming", "dbms", "operating systems",
        "git", "github", "docker", "kubernetes", "aws", "azure", "gcp",
        "vercel", "linux", "rest api", "postgresql", "mysql", "mongodb",
        "pytest", "ci/cd", "pypdf2", "ast"
    },
    "Data & Analytics": {
        "excel", "power bi", "tableau", "sql", "python", "r", "statistics",
        "data visualization", "a/b testing", "data cleaning", "etl",
        "google analytics", "looker", "forecasting", "dashboards"
    },
    "Business & Product": {
        "project management", "agile", "scrum", "jira", "stakeholder management",
        "market research", "business analysis", "strategy", "product roadmap",
        "kpi", "okr", "requirements gathering", "consulting", "process improvement",
        "microsoft office", "powerpoint", "presentation"
    },
    "Finance & Accounting": {
        "financial modeling", "valuation", "accounting", "gaap", "ifrs",
        "budgeting", "forecasting", "audit", "taxation", "risk management",
        "financial analysis", "tally", "sap", "quickbooks", "excel",
        "corporate finance", "investment banking", "equity research", "bloomberg"
    },
    "Marketing & Sales": {
        "seo", "sem", "social media marketing", "content writing", "copywriting",
        "digital marketing", "email marketing", "meta ads", "google ads",
        "crm", "salesforce", "hubspot", "lead generation", "b2b sales",
        "b2c sales", "brand management", "campaign management", "canva"
    },
    "Design & Media": {
        "figma", "adobe photoshop", "photoshop", "illustrator", "premiere pro",
        "after effects", "ui/ux", "wireframing", "prototyping", "user research",
        "graphic design", "video editing", "typography", "canva", "design thinking"
    },
    "HR & Operations": {
        "recruitment", "talent acquisition", "onboarding", "employee engagement",
        "payroll", "hris", "performance management", "labor law",
        "supply chain", "logistics", "inventory management", "procurement",
        "operations management", "vendor management", "six sigma", "lean"
    }
}

# Flatten all skills into one lookup set
ALL_SKILLS = set().union(*DOMAIN_SKILLS.values())

# Map synonyms/abbreviations to a single canonical name
SKILL_ALIASES = {
    "object-oriented programming": "oop",
    "sklearn": "scikit-learn",
    "natural language processing": "nlp",
    "html/css": "html",
    "adobe photoshop": "photoshop",
}

# Multi-field role profiles for automatic job recommendations
ROLE_PROFILES = {
    "ML / NLP Engineer Intern": {
        "domain": "Tech & AI",
        "core": {"python", "machine learning", "nlp", "scikit-learn", "pandas", "numpy", "tf-idf", "cosine similarity"},
        "bonus": {"pytorch", "tensorflow", "huggingface", "streamlit", "flask", "docker", "aws", "spacy", "nltk"}
    },
    "Software Developer (SDE) Intern": {
        "domain": "Tech & AI",
        "core": {"python", "c++", "data structures", "algorithms", "oop", "git", "github"},
        "bonus": {"java", "javascript", "sql", "operating systems", "dbms", "docker", "linux"}
    },
    "Data / Business Analyst": {
        "domain": "Data & Analytics",
        "core": {"sql", "excel", "data visualization", "power bi", "tableau", "python"},
        "bonus": {"statistics", "r", "a/b testing", "dashboards", "forecasting", "google analytics"}
    },
    "Product Manager / Associate PM": {
        "domain": "Business & Product",
        "core": {"project management", "agile", "scrum", "stakeholder management", "market research", "kpi"},
        "bonus": {"jira", "product roadmap", "sql", "a/b testing", "wireframing", "strategy"}
    },
    "Financial Analyst / Accountant": {
        "domain": "Finance & Accounting",
        "core": {"excel", "financial modeling", "financial analysis", "accounting", "budgeting", "forecasting"},
        "bonus": {"valuation", "gaap", "ifrs", "audit", "taxation", "tally", "sap", "bloomberg"}
    },
    "Digital Marketing Specialist": {
        "domain": "Marketing & Sales",
        "core": {"digital marketing", "seo", "social media marketing", "content writing", "google analytics", "campaign management"},
        "bonus": {"sem", "google ads", "meta ads", "email marketing", "copywriting", "canva", "crm"}
    },
    "Sales / Business Development": {
        "domain": "Marketing & Sales",
        "core": {"b2b sales", "lead generation", "crm", "presentation", "stakeholder management"},
        "bonus": {"salesforce", "hubspot", "b2c sales", "market research", "negotiation"}
    },
    "UI/UX or Graphic Designer": {
        "domain": "Design & Media",
        "core": {"figma", "ui/ux", "wireframing", "prototyping", "graphic design", "typography"},
        "bonus": {"user research", "photoshop", "illustrator", "canva", "design thinking", "after effects"}
    },
    "HR / Talent Acquisition Associate": {
        "domain": "HR & Operations",
        "core": {"recruitment", "talent acquisition", "onboarding", "employee engagement", "excel"},
        "bonus": {"payroll", "hris", "performance management", "labor law", "presentation"}
    },
    "Operations / Supply Chain Analyst": {
        "domain": "HR & Operations",
        "core": {"operations management", "supply chain", "excel", "vendor management", "process improvement"},
        "bonus": {"logistics", "inventory management", "procurement", "six sigma", "lean", "sql"}
    }
}

def extract_text_from_pdf(pdf_file):
    """Extract all text from an uploaded PDF file."""
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + " "
    return text

def clean_text(text):
    """Normalize spaces and lowercase."""
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()

def extract_skills(text):
    """Match known skills across all fields (handling aliases and c vs c++)."""
    found = set()
    for skill in ALL_SKILLS:
        if skill == "c":
            pattern = r'(?<!\w)c(?!\w|\+\+)'
        else:
            pattern = r'(?<!\w)' + re.escape(skill) + r'(?!\w)'

        if re.search(pattern, text):
            canonical = SKILL_ALIASES.get(skill, skill)
            found.add(canonical)
    return found

def detect_primary_domain(resume_skills):
    """Detect the candidate's main career domain based on skill counts."""
    domain_scores = {
        domain: len(resume_skills & skills)
        for domain, skills in DOMAIN_SKILLS.items()
    }
    best_domain = max(domain_scores, key=domain_scores.get)
    return best_domain if domain_scores[best_domain] > 0 else "General"

def recommend_roles(resume_skills):
    """Rank job roles across all industries by skill overlap."""
    recommendations = []
    for role, reqs in ROLE_PROFILES.items():
        core = reqs["core"]
        bonus = reqs["bonus"]
        core_matched = len(resume_skills & core)
        bonus_matched = len(resume_skills & bonus)
        score = (0.8 * (core_matched / len(core)) + 0.2 * (bonus_matched / len(bonus))) * 100
        if score > 0:
            recommendations.append({
                "role": role,
                "domain": reqs["domain"],
                "score": round(score, 1),
                "missing": sorted(core - resume_skills)
            })
    recommendations.sort(key=lambda x: x["score"], reverse=True)
    return recommendations

def generate_improvement_tips(resume_raw, resume_clean, resume_skills, domain):
    """Give universal + domain-specific resume tips for top companies."""
    tips = []
    word_count = len(resume_clean.split())

    # --- Universal Tips (apply to EVERY field) ---
    metrics = re.findall(r'\b\d+%|\b\d+\+|\b\d+x\b|\$\d+|\₹\d+', resume_raw)
    if len(metrics) < 3:
        tips.append(
            "**Add measurable impact & numbers:** Top employers love results over duties. "
            "Quantify your bullets (e.g., *'Increased sales by 20%'*, *'Cut processing time by 35%'*, "
            "or *'Managed a budget/team of X'*)."
        )

    action_verbs = {
        "built", "developed", "engineered", "designed", "implemented", "deployed",
        "optimized", "automated", "led", "managed", "launched", "increased",
        "reduced", "created", "analyzed", "streamlined", "negotiated"
    }
    found_verbs = {v for v in action_verbs if re.search(rf'\b{v}\b', resume_clean)}
    if len(found_verbs) < 4:
        tips.append(
            "**Use stronger action verbs:** Start bullets with words like *Led, Launched, "
            "Streamlined, Optimized, Analyzed,* or *Increased* instead of passive phrases."
        )

    if "linkedin" not in resume_clean:
        tips.append("**Add your LinkedIn profile:** Include a clean, customized LinkedIn URL in your header.")

    if domain in {"Tech & AI", "Data & Analytics"} and "github" not in resume_clean:
        tips.append("**Add your GitHub link:** Technical recruiters want to inspect your code, READMEs, and projects.")
    elif domain == "Design & Media" and "portfolio" not in resume_clean and "behance" not in resume_clean and "dribbble" not in resume_clean:
        tips.append("**Link your design portfolio (Behance / Dribbble / Notion):** Visual proof of work is essential for top design roles.")

    # --- Domain-Specific Big-Company Upgrades ---
    if domain == "Tech & AI":
        if not (resume_skills & {"aws", "azure", "gcp"}):
            tips.append("**Add Cloud exposure (AWS / GCP / Azure):** Deploying a project in the cloud makes you stand out for product-based companies.")
        if "docker" not in resume_skills and "kubernetes" not in resume_skills:
            tips.append("**Add Docker / CI/CD:** Containerizing an app shows production-ready engineering skills.")
    elif domain == "Finance & Accounting":
        if "financial modeling" not in resume_skills or "valuation" not in resume_skills:
            tips.append("**Highlight Financial Modeling & Valuation:** Big finance firms look for DCF, comps, and Excel modeling fluency.")
        if "sql" not in resume_skills and "power bi" not in resume_skills:
            tips.append("**Add a data tool (Power BI / Tableau / SQL):** Combining finance fundamentals with analytics is a huge edge.")
    elif domain == "Marketing & Sales":
        if "google analytics" not in resume_skills and "crm" not in resume_skills:
            tips.append("**List analytics or CRM tools (Google Analytics, HubSpot, Salesforce):** Shows you run data-backed campaigns and pipelines.")
    elif domain == "Business & Product":
        if "sql" not in resume_skills and "kpi" not in resume_skills:
            tips.append("**Show metrics fluency (KPIs, OKRs, SQL, or Excel):** Top consulting and PM teams prioritize data-driven decision-making.")
    elif domain == "HR & Operations":
        if "six sigma" not in resume_skills and "hris" not in resume_skills and "power bi" not in resume_skills:
            tips.append("**Add process/HR tools (HRIS, SAP, Six Sigma, or dashboards):** Signals readiness for large-scale enterprise teams.")

    # --- Length Check ---
    if word_count < 180:
        tips.append(f"**Expand your resume ({word_count} words detected):** Add more detail on what you accomplished, tools used, and outcomes.")
    elif word_count > 650:
        tips.append(f"**Trim for readability ({word_count} words detected):** Aim for a crisp 1-page resume for entry-level/mid roles by removing filler.")

    return tips

# App UI
st.title("🎯 Universal Smart Resume & Job Matcher")
st.write("Works across **Tech, Business, Finance, Marketing, Design, HR & Operations**. Upload any resume to see best-suited roles, big-company improvement tips, and an optional Job Description match.")

uploaded_file = st.file_uploader("Upload Resume (PDF format)", type=["pdf"])
job_description = st.text_area("Paste Job Description (JD) here (optional):", height=180)

if st.button("Analyze Resume", type="primary"):
    if uploaded_file is None:
        st.warning("⚠️ Please upload a resume (PDF) first.")
    else:
        with st.spinner("Analyzing resume across industries..."):
            resume_raw = extract_text_from_pdf(uploaded_file)
            resume_clean = clean_text(resume_raw)
            resume_skills = extract_skills(resume_clean)
            primary_domain = detect_primary_domain(resume_skills)

            st.caption(f"Detected primary field: **{primary_domain}**")

            # 1. JD Match Analysis (if JD provided)
            if job_description.strip():
                jd_clean = clean_text(job_description)
                vectorizer = TfidfVectorizer(stop_words='english')
                tfidf_matrix = vectorizer.fit_transform([resume_clean, jd_clean])
                similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]

                jd_skills = extract_skills(jd_clean)
                matched_skills = sorted(jd_skills & resume_skills)
                missing_skills = sorted(jd_skills - resume_skills)

                skill_score = (len(matched_skills) / len(jd_skills) * 100) if jd_skills else 0
                score = round((0.7 * skill_score) + (0.3 * similarity * 100), 2) if jd_skills else round(similarity * 100, 2)

                st.divider()
                st.subheader("📊 Job Description Match")
                st.metric(label="Match Score", value=f"{score}%")
                if score >= 70:
                    st.success("🔥 High Match! Your resume aligns strongly with this job description.")
                elif score >= 45:
                    st.info("⚖️ Moderate Match. Adding key requirements can boost your chances.")
                else:
                    st.error("📉 Low Match. Major keywords or requirements from the JD are missing.")

                if matched_skills:
                    st.write("**✅ Matched Skills:**")
                    cols = st.columns(3)
                    for idx, skill in enumerate(matched_skills):
                        cols[idx % 3].write(f"• **{skill}**")

                if missing_skills:
                    st.write("**📌 Missing Skills / Keywords:**")
                    cols = st.columns(3)
                    for idx, skill in enumerate(missing_skills):
                        cols[idx % 3].write(f"• **{skill}**")
                elif jd_skills:
                    st.success("🎉 You matched all detected skills from the JD!")

            # 2. Recommended Job Roles (Across All Fields)
            st.divider()
            st.subheader("💼 Best-Suited Job Roles")
            role_recs = recommend_roles(resume_skills)
            if role_recs:
                for rec in role_recs[:4]:
                    st.progress(rec["score"] / 100, text=f"**{rec['role']}** ({rec['domain']}) — {rec['score']}% fit")
                    if rec["missing"]:
                        st.caption(f"Add these core skills to boost fit: {', '.join(rec['missing'])}")
            else:
                st.info("Couldn't detect specific domain keywords—try uploading a text-based PDF resume (not a scanned image).")

            # 3. Resume Improvement Tips
            st.divider()
            st.subheader("🚀 How to Improve This Resume for Top Companies")
            tips = generate_improvement_tips(resume_raw, resume_clean, resume_skills, primary_domain)
            if tips:
                for tip in tips:
                    st.markdown(f"- {tip}")
            else:
                st.success("This resume already hits the key benchmarks for top companies!")