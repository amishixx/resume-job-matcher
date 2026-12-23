"""Smart Resume-to-Job Matcher

Compares a resume (PDF or pasted text) with a job description using TF-IDF and
cosine similarity, then shows what the job asks for that the resume already
says, and what it doesn't.

Run locally:  streamlit run app.py
"""

import html
import re

import altair as alt
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

TEAL = "#0E7490"
GREEN = "#16A34A"
AMBER = "#D97706"
RED = "#DC2626"

# Words that show up in almost every job post and say nothing about skills.
EXTRA_STOP = {
    "experience", "experienced", "work", "working", "works", "team", "teams",
    "ability", "able", "strong", "good", "great", "excellent", "looking",
    "join", "role", "position", "candidate", "candidates", "company",
    "responsibilities", "requirements", "required", "preferred", "plus",
    "including", "include", "etc", "will", "must", "should", "years", "year",
    "knowledge", "understanding", "familiarity", "proficiency", "using",
    "use", "new", "help", "make", "etc.", "day", "per", "well", "like",
    "opportunity", "environment", "across", "within", "related", "ensure",
    "skills", "skill", "exposure", "concepts", "nice", "have", "having",
}
STOP_WORDS = list(ENGLISH_STOP_WORDS.union(EXTRA_STOP))

# Keeps things like c++, c#, node.js and scikit-learn as single tokens.
TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9\+\#\.\-]*"


# Recognised skills and tools get a priority boost, because a single job post
# gives TF-IDF nothing to rank on beyond word counts.
SKILL_TERMS = {
    "python", "java", "javascript", "typescript", "c", "c++", "c#", "r", "go",
    "rust", "sql", "mysql", "postgresql", "mongodb", "nosql", "html", "css",
    "react", "angular", "vue", "node.js", "nodejs", "django", "flask", "fastapi",
    "streamlit", "git", "github", "docker", "kubernetes", "aws", "azure", "gcp",
    "linux", "rest", "api", "apis", "pandas", "numpy", "scipy", "matplotlib",
    "seaborn", "scikit-learn", "sklearn", "tensorflow", "pytorch", "keras",
    "nlp", "opencv", "spark", "hadoop", "tableau", "power bi", "excel", "agile",
    "scrum", "ci/cd", "jira", "etl", "llm", "llms", "mlops", "oop", "statistics",
    "classification", "regression", "clustering", "transformers", "bert",
    "machine learning", "deep learning", "data science", "data analysis",
    "data visualization", "natural language", "language processing",
    "computer vision", "neural networks", "feature engineering",
    "model evaluation", "generative ai", "prompt engineering", "unit testing",
    "data structures", "algorithms", "rest apis", "cloud",
}
SKILL_BOOST = 3.0


def is_skill(term: str) -> bool:
    return term in SKILL_TERMS or (" " in term and all(p in SKILL_TERMS for p in term.split()))

SECTION_ALIASES = {
    "Skills": [
        "skills", "technical skills", "key skills", "core competencies",
        "technologies", "tech stack",
    ],
    "Experience": [
        "experience", "work experience", "professional experience",
        "employment", "internships", "internship experience",
    ],
    "Projects": ["projects", "personal projects", "academic projects"],
    "Education": ["education", "academic background", "qualifications"],
}

SAMPLE_JD = """Machine Learning Intern

We are looking for a machine learning intern to join our data team. You will
build and evaluate models, clean datasets and ship small features to production.

Requirements
- Proficiency in Python and libraries such as pandas, NumPy and scikit-learn
- Understanding of machine learning concepts: classification, regression,
  feature engineering and model evaluation
- Experience with SQL and data visualization
- Familiarity with Git, Docker and REST APIs
- Exposure to natural language processing or deep learning (PyTorch or TensorFlow)
- Good communication skills and ability to work in an agile team

Nice to have
- Experience deploying models with FastAPI or Streamlit
- Knowledge of cloud platforms such as AWS
"""

SAMPLE_RESUME = """Alex Sharma
alex.sharma@example.com | +91 98765 43210 | github.com/alexsharma | linkedin.com/in/alexsharma

Education
B.Tech in Computer Science, 2022 - 2026. CGPA 8.6

Skills
Python, C++, SQL, pandas, NumPy, scikit-learn, Git, Linux, Streamlit, REST APIs

Projects
Spam Classifier: built a text classification model with TF-IDF and logistic
regression, evaluated using precision, recall and F1 score.
Sales Dashboard: cleaned a retail dataset with pandas and built interactive
data visualization in Streamlit.
Weather Bot: created a Telegram bot that calls REST APIs and replies with forecasts.

Experience
Intern, Data Team: automated weekly reports with Python and SQL, saving 4 hours
per week. Worked with Git in a team of five.
"""

# --------------------------------------------------------------------------
# Text extraction and cleaning
# --------------------------------------------------------------------------


def extract_pdf_text(file) -> str:
    """Return the text of every page in a PDF, or an empty string."""
    reader = PdfReader(file)
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages).strip()


def clean_text(text: str) -> str:
    """Light cleanup that keeps line breaks (needed to find section headings)."""
    text = text.replace("\u2022", " ").replace("\u00a0", " ")
    return re.sub(r"[ \t]+", " ", text)


# --------------------------------------------------------------------------
# Matching logic
# --------------------------------------------------------------------------


SEGMENT_SPLIT = re.compile(r"[\n,;:()\[\]|/\u2022]+|\s[-\u2013\u2014]+\s|[.!?](?=\s|$)")
STOP_SET = set(STOP_WORDS)


def analyze(text: str, ngram_range=(1, 2)):
    """Split text into single words and, optionally, two-word phrases.

    Phrases are only built from neighbouring words inside the same clause, so
    line breaks, commas and stop words never glue unrelated words together.
    """
    terms = []
    for segment in SEGMENT_SPLIT.split(text.lower()):
        tokens = [t.rstrip("-.") for t in re.findall(TOKEN_PATTERN, segment)]
        tokens = [t for t in tokens if t]
        terms += [t for t in tokens if t not in STOP_SET]
        if ngram_range[1] >= 2:
            terms += [
                f"{a} {b}"
                for a, b in zip(tokens, tokens[1:])
                if a not in STOP_SET and b not in STOP_SET
            ]
    return terms


def make_vectorizer(ngram_range):
    return TfidfVectorizer(
        analyzer=lambda text: analyze(text, ngram_range),
        sublinear_tf=True,
    )


def text_similarity(resume: str, jd: str, ngram_range) -> float:
    """Cosine similarity between TF-IDF vectors of resume and job description."""
    vec = make_vectorizer(ngram_range)
    matrix = vec.fit_transform([resume, jd])
    return float(cosine_similarity(matrix[0], matrix[1])[0][0])


def prune_redundant(rows):
    """Drop a single word when a phrase containing it has the same status."""
    phrases = {r["keyword"]: r["in_resume"] for r in rows if " " in r["keyword"]}
    kept = []
    for row in rows:
        word = row["keyword"]
        if " " not in word and any(
            word in phrase.split() and status == row["in_resume"]
            for phrase, status in phrases.items()
        ):
            continue
        kept.append(row)
    return kept


def jd_keywords(jd: str, resume: str, ngram_range, top_n: int):
    """Top job-description terms by TF-IDF weight, flagged if the resume has them."""
    vec = make_vectorizer(ngram_range)
    weights = vec.fit_transform([jd]).toarray()[0]
    terms = vec.get_feature_names_out()
    analyzer = vec.build_analyzer()
    resume_terms = set(analyzer(resume))

    candidates = []
    for term, weight in zip(terms, weights):
        if len(term) == 1 and term not in {"c", "r"}:
            continue
        score = float(weight) * (SKILL_BOOST if is_skill(term) else 1.0)
        candidates.append({"keyword": term, "weight": score, "in_resume": term in resume_terms})

    candidates.sort(key=lambda r: (-r["weight"], r["keyword"]))
    rows = candidates[: top_n * 3]

    return prune_redundant(rows)[:top_n], analyzer


def split_sections(text: str) -> dict:
    """Split a resume into Skills / Experience / Projects / Education by heading."""
    lookup = {alias: name for name, aliases in SECTION_ALIASES.items() for alias in aliases}
    buckets, current = {}, None
    for line in text.splitlines():
        key = line.strip().lower().rstrip(":").strip()
        if key in lookup:
            current = lookup[key]
            buckets.setdefault(current, [])
        elif current:
            buckets[current].append(line)
    sections = {name: "\n".join(lines).strip() for name, lines in buckets.items()}
    return {name: body for name, body in sections.items() if len(body.split()) >= 3}


def section_coverage(sections: dict, keywords: list, analyzer) -> pd.DataFrame:
    """Share of the job's keywords found inside each resume section."""
    rows = []
    wanted = [k["keyword"] for k in keywords]
    for name, body in sections.items():
        found = set(analyzer(body))
        hits = sum(1 for w in wanted if w in found)
        rows.append({"section": name, "coverage": round(100 * hits / max(len(wanted), 1))})
    return pd.DataFrame(rows)


def ats_checks(text: str, sections: dict):
    """Simple structural checks that applicant tracking systems tend to care about."""
    words = len(text.split())
    return [
        (
            "Text can be read from the file",
            words > 100,
            "Very little text was found. If your PDF is a scan or an image, export it as a text PDF.",
        ),
        (
            "Email address found",
            bool(re.search(r"[\w\.\-]+@[\w\.\-]+\.\w+", text)),
            "Put your email near the top as plain text.",
        ),
        (
            "Phone number found",
            bool(re.search(r"\+?\d[\d\s\-\(\)]{8,}\d", text)),
            "Add a phone number as plain text.",
        ),
        (
            "LinkedIn or GitHub link found",
            bool(re.search(r"linkedin\.com|github\.com", text, re.I)),
            "Link your profile or code. Recruiters click these.",
        ),
        (
            "Standard section headings found (3 or more)",
            len(sections) >= 3,
            "Use plain headings such as Skills, Experience, Projects and Education.",
        ),
        (
            "Length between 250 and 1000 words",
            250 <= words <= 1000,
            f"Your resume has {words} words. Aim for one or two pages.",
        ),
    ]


def run_analysis(resume: str, jd: str, ngram_range, top_n: int) -> dict:
    resume, jd = clean_text(resume), clean_text(jd)
    keywords, analyzer = jd_keywords(jd, resume, ngram_range, top_n)
    if not keywords:
        raise ValueError("No usable keywords were found in the job description.")

    matched = [k for k in keywords if k["in_resume"]]
    coverage = len(matched) / len(keywords)
    similarity = text_similarity(resume, jd, ngram_range)

    # Raw cosine similarity for a resume and a job post is usually 0.2 - 0.5,
    # so it is scaled (0.4 and above counts as full marks) before blending.
    score = round(100 * (0.6 * coverage + 0.4 * min(similarity / 0.4, 1.0)))

    sections = split_sections(resume)
    return {
        "score": score,
        "coverage": round(100 * coverage),
        "similarity": round(100 * similarity),
        "keywords": keywords,
        "sections": section_coverage(sections, keywords, analyzer),
        "ats": ats_checks(resume, sections),
        "jd": jd,
    }


# --------------------------------------------------------------------------
# Presentation helpers
# --------------------------------------------------------------------------


def score_color(score: int) -> str:
    return GREEN if score >= 70 else AMBER if score >= 45 else RED


def verdict(score: int, missing: int) -> str:
    if score >= 70:
        return f"Strong match. {missing} keywords left to cover." if missing else "Strong match."
    if score >= 45:
        return f"Decent match. Close the {missing} gaps below to get stronger."
    return "Low match. This resume needs tailoring for this job."


def chips(words, color: str) -> str:
    return "".join(f'<span class="chip" style="background:{color}">{html.escape(w)}</span>' for w in words)


def highlight_jd(jd: str, keywords: list) -> str:
    """Return the job description as HTML, marking found and missing keywords."""
    status = {k["keyword"].lower(): k["in_resume"] for k in keywords}
    ordered = sorted(status, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![\w+#])(" + "|".join(re.escape(w) for w in ordered) + r")(?![\w+#])",
        re.IGNORECASE,
    )

    def mark(match):
        word = match.group(0)
        css = "hit" if status[word.lower()] else "miss"
        return f'<mark class="{css}">{word}</mark>'

    safe = html.escape(jd)
    return pattern.sub(mark, safe)


def build_report(result: dict) -> str:
    kws = result["keywords"]
    lines = [
        "SMART RESUME-TO-JOB MATCHER REPORT",
        "",
        f"Overall match: {result['score']}%",
        f"Keyword coverage: {result['coverage']}%",
        f"Text similarity: {result['similarity']}%",
        "",
        "Keywords found in your resume:",
        *[f"  + {k['keyword']}" for k in kws if k["in_resume"]],
        "",
        "Keywords the job asks for that your resume is missing:",
        *[f"  - {k['keyword']}" for k in kws if not k["in_resume"]],
    ]
    return "\n".join(lines)


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700&display=swap');

h1, h2, h3 {{ font-family: 'Bricolage Grotesque', system-ui, sans-serif !important; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 2.2rem; max-width: 1150px; }}

.hero-title {{ font-family: 'Bricolage Grotesque', system-ui, sans-serif; font-size: 2.4rem;
              font-weight: 700; line-height: 1.15; margin: 0 0 .35rem 0; }}
.hero-sub {{ opacity: .75; font-size: 1.05rem; margin-bottom: 1.4rem; max-width: 60ch; }}

.ring-wrap {{ position: relative; width: 190px; height: 190px; margin: .5rem auto 1rem auto; }}
.ring {{ position: absolute; inset: 0; border-radius: 50%;
        background: conic-gradient(var(--c) calc(var(--p) * 1%), rgba(128,128,128,.22) 0);
        -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 16px), #000 calc(100% - 15px));
        mask: radial-gradient(farthest-side, transparent calc(100% - 16px), #000 calc(100% - 15px)); }}
.ring-num {{ position: absolute; inset: 0; display: grid; place-items: center;
            font-family: 'Bricolage Grotesque', system-ui, sans-serif; font-size: 2.8rem; font-weight: 700; }}
.verdict {{ text-align: center; font-size: 1.1rem; margin-bottom: 1rem; }}

.chip {{ color: #fff; padding: 4px 11px; border-radius: 999px; margin: 3px 4px 3px 0;
        display: inline-block; font-size: .85rem; }}

.jd-view {{ white-space: pre-wrap; line-height: 1.75; max-width: 75ch; max-height: 440px;
           overflow: auto; padding: .4rem .2rem; font-size: .96rem; }}
mark.hit {{ background: #BBF7D0; color: #14532D; padding: 0 3px; border-radius: 3px; }}
mark.miss {{ background: transparent; color: inherit;
            text-decoration: underline wavy {RED}; text-underline-offset: 4px; }}
.legend {{ font-size: .88rem; opacity: .8; margin-bottom: .5rem; }}
</style>
"""

# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------


def load_sample():
    st.session_state["jd_text"] = SAMPLE_JD
    st.session_state["resume_paste"] = SAMPLE_RESUME


def read_resume(uploaded, pasted: str) -> str:
    if uploaded is not None:
        return extract_pdf_text(uploaded)
    return pasted.strip()


def render_results(result: dict):
    kws = result["keywords"]
    matched = [k["keyword"] for k in kws if k["in_resume"]]
    missing = [k["keyword"] for k in kws if not k["in_resume"]]

    tab_overview, tab_keywords, tab_fix = st.tabs(["Overview", "Keywords", "How to improve"])

    with tab_overview:
        left, right = st.columns([1, 1.4], gap="large")
        with left:
            color = score_color(result["score"])
            st.markdown(
                f'<div class="ring-wrap"><div class="ring" style="--p:{result["score"]};--c:{color}"></div>'
                f'<div class="ring-num">{result["score"]}%</div></div>'
                f'<div class="verdict">{verdict(result["score"], len(missing))}</div>',
                unsafe_allow_html=True,
            )
            m1, m2 = st.columns(2)
            m1.metric("Keyword coverage", f"{result['coverage']}%", help="Share of the job's top keywords found in your resume.")
            m2.metric("Text similarity", f"{result['similarity']}%", help="TF-IDF cosine similarity of the full texts.")
        with right:
            st.subheader("Where your keywords appear")
            if result["sections"].empty:
                st.info(
                    "No standard section headings were found, so this view is empty. "
                    "Use headings like Skills, Experience, Projects and Education."
                )
            else:
                chart = (
                    alt.Chart(result["sections"])
                    .mark_bar(color=TEAL, cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("coverage:Q", title="Job keywords found in section (%)", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("section:N", sort="-x", title=None),
                        tooltip=["section", "coverage"],
                    )
                    .properties(height=max(120, 48 * len(result["sections"])))
                )
                st.altair_chart(chart)
                st.caption("A keyword in the Skills section is easy to see. One backed by a project or job is more convincing.")

    with tab_keywords:
        st.subheader("Your resume against this job")
        st.markdown(
            '<div class="legend"><mark class="hit">Highlighted</mark> words are in your resume. '
            '<mark class="miss">Wavy-underlined</mark> words are missing.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="jd-view">{highlight_jd(result["jd"], kws)}</div>', unsafe_allow_html=True)

        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            st.markdown(f"**In your resume ({len(matched)})**")
            st.markdown(chips(matched, GREEN) or "None yet.", unsafe_allow_html=True)
        with col_b:
            st.markdown(f"**Missing ({len(missing)})**")
            st.markdown(chips(missing, RED) or "Nothing missing.", unsafe_allow_html=True)

        df = pd.DataFrame(kws).rename(columns={"in_resume": "status"})
        df["status"] = df["status"].map({True: "In resume", False: "Missing"})
        chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("weight:Q", title="Importance in the job description"),
                y=alt.Y("keyword:N", sort="-x", title=None),
                color=alt.Color(
                    "status:N",
                    scale=alt.Scale(domain=["In resume", "Missing"], range=[GREEN, RED]),
                    legend=alt.Legend(title=None, orient="bottom"),
                ),
                tooltip=["keyword", "status", alt.Tooltip("weight:Q", format=".3f")],
            )
            .properties(height=max(240, 24 * len(df)))
        )
        st.altair_chart(chart)

        st.download_button(
            "Download keywords as CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="keyword_gaps.csv",
            mime="text/csv",
        )

    with tab_fix:
        st.subheader("Add these first")
        top_missing = [k for k in kws if not k["in_resume"]][:8]
        if top_missing:
            for k in top_missing:
                st.markdown(f"- **{k['keyword']}**")
            st.caption(
                "Only add a keyword you have really used. Put it in your Skills list, or better, "
                "in a project or job bullet that shows how you used it."
            )
        else:
            st.success("Your resume already covers the job's top keywords.")

        st.subheader("Resume checks")
        for label, ok, tip in result["ats"]:
            if ok:
                st.markdown(f"✅ {label}")
            else:
                st.markdown(f"⚠️ {label}. {tip}")

        st.download_button(
            "Download report (.txt)",
            build_report(result),
            file_name="resume_match_report.txt",
            mime="text/plain",
        )


def main():
    st.set_page_config(page_title="Smart Resume-to-Job Matcher", page_icon="🎯", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.header("Settings")
        mode = st.radio(
            "Match on",
            ["Single words", "Words and phrases"],
            index=1,
            help="Phrases catch terms like 'machine learning' or 'data visualization'.",
        )
        top_n = st.slider("Keywords to check", 10, 40, 25, step=5)
        with st.expander("How is the score worked out?"):
            st.markdown(
                "- The job description is scanned for its most important terms using TF-IDF.\n"
                "- **Keyword coverage** is the share of those terms found in your resume.\n"
                "- **Text similarity** is the cosine similarity between both full texts.\n"
                "- The overall score is 60% coverage and 40% similarity.\n\n"
                "It's a guide to wording, not a prediction of any recruiter's decision."
            )
    ngram_range = (1, 1) if mode == "Single words" else (1, 2)

    st.markdown(
        '<div class="hero-title">Does your resume say what this job asks for?</div>'
        '<div class="hero-sub">Upload your resume, paste a job description, and see which keywords you cover and which you miss.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**1. Your resume**")
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")
        with st.expander("Or paste your resume text"):
            pasted = st.text_area("Resume text", key="resume_paste", height=200, label_visibility="collapsed")
    with right:
        st.markdown("**2. The job description**")
        jd = st.text_area(
            "Job description",
            key="jd_text",
            height=262,
            placeholder="Paste the full job description here.",
            label_visibility="collapsed",
        )

    run_col, sample_col, _ = st.columns([1, 1, 4])
    analyze = run_col.button("Analyze match", type="primary")
    sample_col.button("Try sample data", on_click=load_sample)

    if analyze:
        try:
            resume_text = read_resume(uploaded, pasted)
        except Exception:
            st.error("This PDF could not be opened. Try exporting it again, or paste the text instead.")
            st.stop()

        if not resume_text:
            st.error("No resume text found. Upload a text-based PDF (not a scan), or paste the text.")
        elif len(jd.split()) < 30:
            st.error("The job description is too short. Paste the full posting (at least 30 words).")
        else:
            with st.spinner("Comparing..."):
                try:
                    st.session_state["result"] = run_analysis(resume_text, jd, ngram_range, top_n)
                except ValueError as err:
                    st.error(str(err))

    if "result" in st.session_state:
        st.divider()
        render_results(st.session_state["result"])
    else:
        st.info("Add your resume and a job description, then select Analyze match. Or select Try sample data.")


if __name__ == "__main__":
    main()
