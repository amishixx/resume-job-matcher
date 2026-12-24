"""Smart Resume Matcher

Home -> Upload & scan -> Results.

The app reads a resume (PDF or pasted text), works out which field it belongs
to, lists the skills it shows, suggests improvements, compares it with a job
description (optional), and suggests roles and employers that fit.

Run locally:  streamlit run app.py
"""

import html
import re
from urllib.parse import quote_plus

import altair as alt
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------
# Field knowledge: skills, sample job descriptions, roles and employers.
# Skills are listed roughly from most to least commonly asked for.
# Terms are lowercase, at most two words, and contain no stop words.
# --------------------------------------------------------------------------


def _t(text):
    return [t.strip() for t in text.split(",") if t.strip()]


def _roles(*items):
    return [{"name": n, "kw": _t(k)} for n, k in items]


def _cos(*items):
    return [{"name": n, "kind": k, "india": i, "kw": _t(w)} for n, k, i, w in items]


SECTORS = {
    "Software Engineering": {
        "vocab": _t(
            "python, java, javascript, typescript, c++, c#, c, sql, nosql, react, angular, "
            "node.js, django, flask, spring, rest api, microservices, git, github, docker, "
            "kubernetes, aws, azure, gcp, linux, cicd, jenkins, agile, scrum, data structures, "
            "algorithms, oop, unit testing, system design, html, css, mongodb, postgresql, mysql, "
            "android, kotlin, devops, redis, graphql"
        ),
        "jd": """Junior Software Engineer (Backend)

We are hiring a junior backend engineer to build and maintain services for our product.

Responsibilities
- Design and build REST APIs and microservices in Python or Java
- Write clean, tested code with unit testing and code reviews in Git
- Work with SQL and NoSQL databases such as PostgreSQL and MongoDB
- Deploy services using Docker and CI/CD pipelines on AWS

Requirements
- Strong grasp of data structures and algorithms
- Experience with Linux, Agile and Scrum teams
- Good problem solving and communication skills

Nice to have: Kubernetes, Redis, system design basics
""",
        "roles": _roles(
            ("Backend Developer", "python, java, node.js, sql, rest api, microservices, docker"),
            ("Frontend Developer", "javascript, react, html, css, typescript, angular"),
            ("Full-Stack Developer", "react, node.js, sql, rest api, javascript, git"),
            ("DevOps Engineer", "docker, kubernetes, aws, cicd, linux, jenkins"),
        ),
        "companies": _cos(
            ("Google", "Product company", False, "python, java, c++, algorithms, data structures, system design"),
            ("Microsoft", "Product company", False, "c#, azure, java, algorithms, system design, typescript, sql"),
            ("Amazon", "Product company", False, "java, aws, microservices, algorithms, system design, nosql"),
            ("Flipkart", "E-commerce", True, "java, microservices, system design, algorithms, sql, nosql"),
            ("Zoho", "Product company", True, "java, javascript, sql, c, algorithms, data structures"),
            ("TCS", "IT services", True, "java, sql, agile, python, rest api, unit testing"),
            ("Infosys", "IT services", True, "java, python, sql, agile, rest api, cicd"),
        ),
    },
    "Data Science & AI": {
        "vocab": _t(
            "python, sql, machine learning, pandas, numpy, scikit-learn, statistics, "
            "data visualization, data analysis, tableau, power bi, excel, tensorflow, pytorch, "
            "deep learning, nlp, computer vision, feature engineering, model evaluation, "
            "classification, regression, clustering, llm, transformers, mlops, spark, hadoop, "
            "etl, big data, jupyter, matplotlib, seaborn, ab testing, data cleaning, keras, "
            "streamlit, fastapi, r"
        ),
        "jd": """Data Analyst / Junior Data Scientist

We are looking for an analyst to turn data into decisions for our business teams.

Responsibilities
- Clean and analyse data with Python, pandas and SQL
- Build dashboards in Tableau or Power BI for data visualization
- Run statistics, A/B testing and simple machine learning models with scikit-learn
- Present insights to stakeholders

Requirements
- Strong SQL and Excel
- Understanding of statistics, regression and classification
- Experience with Jupyter notebooks and Git
- Communication and problem solving skills

Nice to have: NLP, deep learning, PyTorch, Spark
""",
        "roles": _roles(
            ("Data Analyst", "sql, excel, tableau, power bi, data visualization, pandas"),
            ("Data Scientist", "python, machine learning, statistics, scikit-learn, pandas, feature engineering"),
            ("Machine Learning Engineer", "python, pytorch, tensorflow, mlops, deep learning, model evaluation"),
            ("NLP / AI Engineer", "nlp, transformers, llm, pytorch, python, deep learning"),
        ),
        "companies": _cos(
            ("Google", "Product company", False, "python, machine learning, statistics, tensorflow, sql, deep learning"),
            ("Microsoft", "Product company", False, "python, machine learning, sql, power bi, statistics, nlp"),
            ("Amazon", "Product company", False, "python, sql, machine learning, statistics, ab testing, big data"),
            ("Fractal Analytics", "Analytics firm", True, "python, machine learning, sql, statistics, data visualization, deep learning"),
            ("Tiger Analytics", "Analytics firm", True, "python, sql, machine learning, spark, mlops, data analysis"),
            ("Mu Sigma", "Analytics firm", True, "statistics, sql, data analysis, r, excel, data visualization"),
            ("Deloitte", "Consulting", False, "sql, tableau, power bi, data analysis, excel, statistics"),
            ("LatentView Analytics", "Analytics firm", True, "sql, python, data analysis, tableau, statistics, etl"),
        ),
    },
    "Finance & Accounting": {
        "vocab": _t(
            "financial analysis, financial modeling, accounting, excel, budgeting, forecasting, "
            "valuation, auditing, taxation, gst, tally, sap, ifrs, gaap, reconciliation, "
            "accounts payable, accounts receivable, balance sheet, cash flow, variance analysis, "
            "mis reporting, risk management, compliance, equity research, investment banking, "
            "portfolio management, derivatives, bloomberg, kyc, aml, quickbooks, cfa, bookkeeping, "
            "power bi, sql"
        ),
        "jd": """Financial Analyst

Support the finance team with analysis, reporting and planning.

Responsibilities
- Prepare monthly MIS reporting, variance analysis and forecasting
- Build financial models in Excel to support budgeting and valuation
- Assist with accounts payable, accounts receivable and reconciliation
- Support audit, GST and taxation compliance

Requirements
- Degree in finance or accounting; CFA or MBA Finance is a plus
- Strong Excel and working knowledge of SAP or Tally
- Understanding of balance sheet, cash flow and IFRS
- Attention to detail and communication skills

Nice to have: Power BI, SQL, risk management
""",
        "roles": _roles(
            ("Financial Analyst", "financial analysis, financial modeling, excel, forecasting, budgeting, variance analysis"),
            ("Accountant", "accounting, gst, tally, reconciliation, accounts payable, taxation"),
            ("Equity Research Analyst", "equity research, valuation, financial modeling, bloomberg, excel"),
            ("Auditor", "auditing, ifrs, compliance, risk management, taxation"),
        ),
        "companies": _cos(
            ("Deloitte", "Big Four", False, "auditing, taxation, ifrs, compliance, risk management, financial analysis"),
            ("EY", "Big Four", False, "auditing, taxation, ifrs, compliance, risk management, financial analysis"),
            ("KPMG", "Big Four", False, "auditing, taxation, ifrs, compliance, risk management, financial analysis"),
            ("PwC", "Big Four", False, "auditing, taxation, ifrs, compliance, risk management, financial analysis"),
            ("HDFC Bank", "Bank", True, "risk management, compliance, kyc, financial analysis, portfolio management, accounting"),
            ("ICICI Bank", "Bank", True, "risk management, compliance, kyc, aml, financial analysis, budgeting"),
            ("J.P. Morgan", "Investment bank", False, "financial modeling, valuation, investment banking, risk management, excel, derivatives"),
        ),
    },
    "Marketing & Sales": {
        "vocab": _t(
            "seo, sem, content marketing, social media, google analytics, google ads, email marketing, "
            "copywriting, brand management, market research, crm, salesforce, hubspot, lead generation, "
            "b2b, b2c, campaign management, ab testing, canva, wordpress, influencer marketing, "
            "public relations, negotiation, cold calling, account management, customer acquisition, "
            "funnel, roi, kpi, product marketing, analytics, excel, facebook ads"
        ),
        "jd": """Digital Marketing Executive

Plan and run campaigns that bring in customers and measure what works.

Responsibilities
- Run SEO, SEM and Google Ads campaigns and track ROI with Google Analytics
- Plan content marketing and social media calendars
- Run email marketing and lead generation campaigns
- Use CRM tools such as HubSpot or Salesforce to track the funnel

Requirements
- Strong copywriting and communication skills
- Experience with market research and campaign management
- Basic Canva and WordPress
- Comfortable with Excel and reporting KPIs

Nice to have: A/B testing, influencer marketing, B2B marketing
""",
        "roles": _roles(
            ("Digital Marketing Executive", "seo, google ads, social media, google analytics, email marketing, sem"),
            ("Content Marketer", "content marketing, copywriting, seo, wordpress, social media"),
            ("Sales Executive", "lead generation, crm, negotiation, b2b, cold calling, account management"),
            ("Brand / Product Marketing", "brand management, market research, product marketing, campaign management"),
        ),
        "companies": _cos(
            ("Hindustan Unilever", "Consumer goods", True, "brand management, market research, campaign management, product marketing, kpi, b2c"),
            ("Procter & Gamble", "Consumer goods", False, "brand management, market research, campaign management, product marketing, kpi, b2c"),
            ("Ogilvy", "Agency", False, "campaign management, copywriting, brand management, social media, public relations, content marketing"),
            ("Salesforce", "Software", False, "crm, salesforce, b2b, lead generation, account management, negotiation"),
            ("HubSpot", "Software", False, "content marketing, seo, email marketing, hubspot, lead generation, google analytics"),
            ("Zomato", "Consumer internet", True, "social media, content marketing, google analytics, campaign management, customer acquisition, ab testing"),
        ),
    },
    "Human Resources": {
        "vocab": _t(
            "recruitment, talent acquisition, sourcing, screening, interviewing, onboarding, "
            "employee engagement, payroll, performance management, hris, workday, compensation, "
            "benefits, labor law, employee relations, training, hr policies, ats, hr analytics, "
            "diversity inclusion, attrition, hr operations, compliance, excel"
        ),
        "jd": """HR Executive (Talent Acquisition)

Support hiring and employee experience across the company.

Responsibilities
- Manage the full recruitment cycle: sourcing, screening and interviewing
- Run onboarding for new joiners and keep records in the HRIS
- Support payroll, benefits and performance management cycles
- Handle employee engagement activities and employee relations

Requirements
- Knowledge of HR policies and labor law
- Experience with an ATS and job portals
- Strong communication and stakeholder management
- Proficient in Excel for HR analytics

Nice to have: Workday, training, compliance
""",
        "roles": _roles(
            ("Talent Acquisition Specialist", "recruitment, sourcing, screening, interviewing, ats, talent acquisition"),
            ("HR Generalist", "onboarding, payroll, hr policies, employee relations, hris, compliance"),
            ("Training Specialist", "training, employee engagement, onboarding, performance management"),
            ("HR Analyst", "hr analytics, excel, hris, attrition, compensation"),
        ),
        "companies": _cos(
            ("Randstad", "Staffing", False, "recruitment, sourcing, screening, interviewing, ats, talent acquisition"),
            ("ManpowerGroup", "Staffing", False, "recruitment, sourcing, screening, interviewing, ats, talent acquisition"),
            ("Adecco", "Staffing", False, "recruitment, sourcing, screening, interviewing, ats, talent acquisition"),
            ("TeamLease", "Staffing", True, "recruitment, payroll, compliance, onboarding, hr operations, labor law"),
            ("Quess Corp", "Staffing", True, "recruitment, payroll, onboarding, sourcing, hr operations, screening"),
            ("Accenture", "Consulting", False, "talent acquisition, onboarding, hris, employee engagement, performance management, hr analytics"),
            ("Infosys", "IT services", True, "talent acquisition, onboarding, employee engagement, training, hr analytics, hris"),
        ),
    },
    "Healthcare & Life Sciences": {
        "vocab": _t(
            "patient care, nursing, clinical trials, gcp, medical records, ehr, emr, hipaa, "
            "pharmacovigilance, regulatory affairs, medical coding, icd-10, medication administration, "
            "vital signs, infection control, patient safety, healthcare management, public health, "
            "quality assurance, sop, documentation, research, lab, biotechnology, pharmacology, "
            "diagnosis, triage, cpr, bls, phlebotomy, clinical"
        ),
        "jd": """Clinical Research Associate

Support clinical studies with accurate documentation and a safety focus.

Responsibilities
- Monitor clinical trials following GCP and regulatory affairs requirements
- Maintain medical records and documentation in EHR systems
- Report adverse events and support pharmacovigilance
- Follow SOPs, infection control and patient safety standards

Requirements
- Degree in life sciences, pharmacy or nursing
- Knowledge of ICD-10, HIPAA and quality assurance
- Strong communication and attention to detail

Nice to have: medical coding, public health, research
""",
        "roles": _roles(
            ("Staff Nurse", "nursing, patient care, medication administration, vital signs, infection control"),
            ("Clinical Research Associate", "clinical trials, gcp, regulatory affairs, documentation, pharmacovigilance"),
            ("Medical Coder", "medical coding, icd-10, ehr, hipaa, medical records"),
            ("Healthcare Administrator", "healthcare management, medical records, patient safety, quality assurance"),
        ),
        "companies": _cos(
            ("Apollo Hospitals", "Hospital group", True, "nursing, patient care, medical records, infection control, patient safety, healthcare management"),
            ("Fortis Healthcare", "Hospital group", True, "nursing, patient care, medical records, infection control, patient safety, healthcare management"),
            ("Max Healthcare", "Hospital group", True, "nursing, patient care, medical records, infection control, patient safety, healthcare management"),
            ("IQVIA", "Research organisation", False, "clinical trials, gcp, regulatory affairs, pharmacovigilance, documentation, sop"),
            ("Cipla", "Pharma", True, "quality assurance, regulatory affairs, sop, research, lab, documentation"),
            ("Sun Pharma", "Pharma", True, "quality assurance, regulatory affairs, sop, research, lab, documentation"),
            ("Dr. Reddy's", "Pharma", True, "regulatory affairs, quality assurance, research, clinical trials, pharmacovigilance, sop"),
        ),
    },
    "Core Engineering": {
        "vocab": _t(
            "autocad, solidworks, catia, ansys, matlab, cad, cnc, thermodynamics, fluid mechanics, "
            "manufacturing, quality control, six sigma, lean, iso, project management, "
            "structural analysis, staad pro, revit, construction, surveying, plc, scada, "
            "circuit design, embedded systems, power systems, hvac, maintenance, "
            "root cause, gdt, 3d printing, estimation, site supervision, primavera, ms project"
        ),
        "jd": """Design / Manufacturing Engineer

Design and improve mechanical products and production processes.

Responsibilities
- Create 2D and 3D models in AutoCAD, SolidWorks or CATIA
- Apply GD&T, tolerance analysis and ANSYS simulation
- Improve manufacturing processes using lean and Six Sigma
- Run quality control checks and root cause analysis, following ISO standards

Requirements
- Degree in mechanical, civil or electrical engineering
- Knowledge of thermodynamics and fluid mechanics
- Experience with MATLAB and project management (MS Project)
- Good communication and teamwork

Nice to have: PLC, 3D printing, maintenance
""",
        "roles": _roles(
            ("Mechanical Design Engineer", "autocad, solidworks, catia, gdt, ansys, cad"),
            ("Civil / Site Engineer", "autocad, staad pro, revit, construction, site supervision, estimation"),
            ("Electrical / Automation Engineer", "plc, scada, circuit design, power systems, matlab"),
            ("Quality / Manufacturing Engineer", "quality control, six sigma, lean, iso, root cause, manufacturing"),
        ),
        "companies": _cos(
            ("Larsen & Toubro", "Engineering & construction", True, "construction, project management, structural analysis, estimation, autocad, site supervision"),
            ("Tata Motors", "Automotive", True, "catia, manufacturing, six sigma, lean, quality control, root cause"),
            ("Mahindra & Mahindra", "Automotive", True, "manufacturing, cad, quality control, lean, solidworks, maintenance"),
            ("Siemens", "Industrial technology", False, "plc, scada, power systems, matlab, circuit design, project management"),
            ("ABB", "Industrial technology", False, "plc, scada, power systems, embedded systems, maintenance, matlab"),
            ("Bosch", "Engineering & technology", False, "embedded systems, manufacturing, quality control, lean, matlab, cad"),
            ("BHEL", "Power equipment", True, "power systems, thermodynamics, manufacturing, maintenance, autocad, quality control"),
        ),
    },
    "Design & Creative": {
        "vocab": _t(
            "figma, ux design, ui design, user research, wireframing, prototyping, usability testing, "
            "design systems, adobe xd, sketch, photoshop, illustrator, indesign, after effects, "
            "premiere pro, canva, typography, branding, visual design, motion graphics, video editing, "
            "3d modeling, blender, interaction design, information architecture, accessibility, "
            "responsive design, html, css, storytelling, portfolio"
        ),
        "jd": """UI/UX Designer

Design clear, accessible interfaces for our web and mobile products.

Responsibilities
- Run user research and usability testing
- Create wireframing, prototyping and interaction flows in Figma
- Build and maintain design systems with strong typography and visual design
- Work with developers on responsive design and accessibility

Requirements
- Portfolio showing UX design and UI design projects
- Experience with Figma, Adobe XD or Sketch
- Familiarity with Photoshop and Illustrator
- Storytelling, collaboration and communication skills

Nice to have: motion graphics, After Effects, HTML and CSS
""",
        "roles": _roles(
            ("UI/UX Designer", "figma, wireframing, prototyping, user research, design systems, ux design"),
            ("Graphic Designer", "photoshop, illustrator, indesign, branding, typography, canva"),
            ("Motion / Video Designer", "after effects, premiere pro, motion graphics, video editing"),
            ("Product Designer", "ux design, user research, usability testing, interaction design, figma"),
        ),
        "companies": _cos(
            ("Adobe", "Software", False, "ux design, ui design, prototyping, user research, design systems, visual design"),
            ("Canva", "Software", False, "visual design, branding, typography, ux design, figma, illustrator"),
            ("Google", "Product company", False, "ux design, user research, interaction design, design systems, accessibility, prototyping"),
            ("Swiggy", "Consumer internet", True, "ui design, ux design, figma, prototyping, usability testing, design systems"),
            ("Zomato", "Consumer internet", True, "ui design, ux design, figma, user research, motion graphics, visual design"),
            ("Razorpay", "Fintech", True, "ux design, ui design, figma, design systems, user research, interaction design"),
            ("Ogilvy", "Agency", False, "branding, photoshop, illustrator, typography, video editing, storytelling"),
        ),
    },
    "Operations & Supply Chain": {
        "vocab": _t(
            "supply chain, logistics, procurement, inventory management, warehouse management, "
            "vendor management, demand planning, forecasting, erp, sap, oracle, six sigma, lean, "
            "process improvement, kpi, sourcing, negotiation, import export, customs, transportation, "
            "fleet management, order management, quality assurance, mis reporting, excel, "
            "project management, cost reduction, sla"
        ),
        "jd": """Supply Chain Analyst

Keep goods moving and costs down across our supply chain.

Responsibilities
- Run demand planning and forecasting using Excel and ERP (SAP)
- Manage inventory management, warehouse management and logistics
- Handle procurement, vendor management and negotiation
- Track KPIs and SLAs and prepare MIS reporting

Requirements
- Understanding of supply chain, transportation and import export
- Process improvement using lean or Six Sigma
- Strong communication and stakeholder management

Nice to have: customs, Oracle, project management
""",
        "roles": _roles(
            ("Supply Chain Analyst", "supply chain, demand planning, forecasting, excel, erp"),
            ("Logistics Coordinator", "logistics, transportation, warehouse management, import export, customs"),
            ("Procurement Executive", "procurement, vendor management, negotiation, sourcing"),
            ("Operations Manager", "process improvement, lean, six sigma, kpi, project management"),
        ),
        "companies": _cos(
            ("Amazon", "E-commerce", False, "supply chain, logistics, inventory management, warehouse management, process improvement, kpi"),
            ("Flipkart", "E-commerce", True, "supply chain, logistics, inventory management, warehouse management, demand planning, kpi"),
            ("Delhivery", "Logistics", True, "logistics, transportation, fleet management, warehouse management, sla, kpi"),
            ("Blue Dart", "Logistics", True, "logistics, transportation, customs, order management, sla, kpi"),
            ("DHL", "Logistics", False, "logistics, import export, customs, transportation, supply chain, process improvement"),
            ("Maersk", "Shipping & logistics", False, "logistics, import export, customs, supply chain, vendor management, sap"),
            ("Reliance Retail", "Retail", True, "supply chain, procurement, vendor management, inventory management, demand planning, erp"),
        ),
    },
    "Education & Training": {
        "vocab": _t(
            "lesson planning, curriculum development, classroom management, teaching, tutoring, "
            "assessment, e-learning, instructional design, lms, moodle, google classroom, "
            "student engagement, differentiated instruction, pedagogy, mentoring, special education, "
            "training, public speaking, educational technology, parent communication, "
            "content creation, b.ed, online teaching, zoom, academic advising, research"
        ),
        "jd": """Teacher / Instructional Designer

Help learners succeed through well-planned, engaging teaching.

Responsibilities
- Prepare lesson planning and curriculum development aligned to standards
- Use classroom management and differentiated instruction to support every student
- Run assessment and give feedback to improve student engagement
- Use LMS tools such as Moodle or Google Classroom for online teaching

Requirements
- B.Ed or a relevant teaching qualification
- Strong communication, public speaking and parent communication
- Familiarity with e-learning and educational technology

Nice to have: instructional design, mentoring, special education
""",
        "roles": _roles(
            ("School Teacher", "lesson planning, classroom management, assessment, pedagogy, curriculum development"),
            ("Instructional Designer", "instructional design, e-learning, lms, curriculum development, content creation"),
            ("Online Tutor", "online teaching, tutoring, zoom, student engagement, assessment"),
            ("Corporate Trainer", "training, public speaking, content creation, mentoring"),
        ),
        "companies": _cos(
            ("upGrad", "Online education", True, "online teaching, instructional design, e-learning, lms, curriculum development, content creation"),
            ("Vedantu", "Online education", True, "online teaching, tutoring, student engagement, assessment, lesson planning, zoom"),
            ("Unacademy", "Online education", True, "teaching, online teaching, public speaking, curriculum development, content creation, assessment"),
            ("Coursera", "Online education", False, "instructional design, e-learning, content creation, educational technology, lms, curriculum development"),
            ("Pearson", "Publishing & assessment", False, "curriculum development, assessment, instructional design, e-learning, content creation, research"),
            ("Teach For India", "Non-profit", True, "classroom management, lesson planning, mentoring, student engagement, pedagogy, parent communication"),
            ("Extramarks", "Education technology", True, "curriculum development, e-learning, content creation, educational technology, lesson planning, assessment"),
        ),
    },
}

SOFT_SKILLS = _t(
    "communication, leadership, teamwork, problem solving, time management, adaptability, "
    "critical thinking, presentation, collaboration, creativity, stakeholder management, "
    "project management, analytical, decision making"
)

ALL_VOCAB = {v for s in SECTORS.values() for v in s["vocab"]}

PRETTY = {
    "node.js": "Node.js", "c++": "C++", "c#": "C#", "javascript": "JavaScript",
    "typescript": "TypeScript", "github": "GitHub", "mysql": "MySQL", "postgresql": "PostgreSQL",
    "mongodb": "MongoDB", "nosql": "NoSQL", "fastapi": "FastAPI", "tensorflow": "TensorFlow",
    "pytorch": "PyTorch", "scikit-learn": "scikit-learn", "power bi": "Power BI",
    "cicd": "CI/CD", "ab testing": "A/B testing", "gdt": "GD&T", "rest api": "REST API",
    "autocad": "AutoCAD", "solidworks": "SolidWorks", "quickbooks": "QuickBooks",
    "hubspot": "HubSpot", "salesforce": "Salesforce", "wordpress": "WordPress",
    "photoshop": "Photoshop", "indesign": "InDesign", "adobe xd": "Adobe XD",
    "icd-10": "ICD-10", "b.ed": "B.Ed", "ms project": "MS Project", "3d printing": "3D printing",
    "3d modeling": "3D modeling", "e-learning": "E-learning", "diversity inclusion": "Diversity & inclusion",
    "staad pro": "STAAD Pro", "catia": "CATIA", "ansys": "ANSYS", "matlab": "MATLAB",
    "google ads": "Google Ads", "facebook ads": "Facebook Ads", "google analytics": "Google Analytics",
    "google classroom": "Google Classroom", "after effects": "After Effects",
    "premiere pro": "Premiere Pro", "adobe": "Adobe", "ms": "MS",
}
ACRONYMS = {
    "sql", "aws", "gcp", "nlp", "etl", "crm", "seo", "sem", "kpi", "sla", "erp", "sap", "gst",
    "ifrs", "gaap", "ehr", "emr", "hipaa", "html", "css", "oop", "ui", "ux", "cad", "cnc", "plc",
    "scada", "hvac", "iso", "mis", "ats", "hris", "lms", "roi", "b2b", "b2c", "sop", "cpr", "bls",
    "llm", "mlops", "api", "cfa", "aml", "kyc", "llms", "bi", "gdt", "hr",
}

# Words that carry no meaning in a job post. "system", "call", "front", "back"
# are kept because "system design" and similar are real skills.
EXTRA_STOP = {
    "experience", "experienced", "work", "working", "works", "team", "teams", "ability",
    "able", "strong", "good", "great", "excellent", "looking", "join", "role", "position",
    "candidate", "candidates", "company", "responsibilities", "requirements", "required",
    "preferred", "plus", "including", "include", "etc", "will", "must", "should", "years",
    "year", "knowledge", "understanding", "familiarity", "proficiency", "using", "use", "new",
    "help", "make", "day", "per", "well", "like", "opportunity", "environment", "across",
    "within", "related", "ensure", "skills", "skill", "exposure", "concepts", "nice", "have",
    "having", "degree", "relevant", "basic", "familiar", "comfortable", "attention", "detail",
}
KEEP = {"system", "call", "front", "back", "bill", "interest", "six", "after"}
STOP_SET = set(ENGLISH_STOP_WORDS.union(EXTRA_STOP)) - KEEP

# Keeps things like c++, c#, node.js and scikit-learn as single tokens.
TOKEN_PATTERN = r"(?u)\b(?:\d+[a-zA-Z]|[a-zA-Z])[a-zA-Z0-9\+\#\.\-]*"
SEGMENT_SPLIT = re.compile(r"[\n,;:()\[\]|/\u2022]+|\s[-\u2013\u2014]+\s|[.!?](?=\s|$)")

SECTION_ALIASES = {
    "Summary": ["summary", "profile", "objective", "career objective", "professional summary", "about me"],
    "Skills": ["skills", "technical skills", "key skills", "core competencies", "technologies", "tech stack"],
    "Experience": [
        "experience", "work experience", "professional experience", "employment",
        "internships", "internship experience", "work history",
    ],
    "Projects": ["projects", "personal projects", "academic projects"],
    "Education": ["education", "academic background", "qualifications"],
}

# --------------------------------------------------------------------------
# Text reading and cleaning
# --------------------------------------------------------------------------


def extract_pdf_text(file) -> str:
    """Return the text of every page in a PDF, or an empty string."""
    reader = PdfReader(file)
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()


def clean_text(text: str) -> str:
    """Light cleanup that keeps line breaks (needed to find section headings)."""
    text = text.replace("\u2022", " ").replace("\u00a0", " ")
    text = re.sub(r"ci\s*/\s*cd", "cicd", text, flags=re.I)
    text = re.sub(r"a\s*/\s*b\s+testing", "ab testing", text, flags=re.I)
    text = re.sub(r"gd\s*&\s*t", "gdt", text, flags=re.I)
    text = re.sub(r"\b(api|kpi|sla)s\b", r"\1", text, flags=re.I)
    return re.sub(r"[ \t]+", " ", text)


def analyze(text: str, ngram_range=(1, 2)):
    """Split text into words and, optionally, two-word phrases.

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


def pretty(term: str) -> str:
    if term in PRETTY:
        return PRETTY[term]
    if term in ACRONYMS:
        return term.upper()
    return term.title()


# --------------------------------------------------------------------------
# Resume scan: field, skills, roles, employers
# --------------------------------------------------------------------------


def rank_sectors(terms: set):
    """Rank fields by how many of their skills the resume shows."""
    rows = []
    for name, sector in SECTORS.items():
        hits = [v for v in sector["vocab"] if v in terms]
        rows.append((name, len(hits) / (len(sector["vocab"]) ** 0.5), hits))
    rows.sort(key=lambda r: -r[1])
    return rows


def found_skills(terms: set, primary: str) -> dict:
    primary_vocab = SECTORS[primary]["vocab"]
    in_field = [v for v in primary_vocab if v in terms]
    other = sorted(v for v in ALL_VOCAB if v in terms and v not in set(primary_vocab))
    soft = [v for v in SOFT_SKILLS if v in terms]
    return {"field": in_field, "other": other, "soft": soft}


def rank_by_overlap(items: list, terms: set) -> list:
    out = []
    for item in items:
        hit = [k for k in item["kw"] if k in terms]
        miss = [k for k in item["kw"] if k not in terms]
        out.append({**item, "hit": hit, "miss": miss, "fit": round(100 * len(hit) / len(item["kw"]))})
    out.sort(key=lambda r: (-r["fit"], r["name"]))
    return out


QUANT_PATTERN = re.compile(
    r"\d+(?:\.\d+)?\s?%|[\u20b9$\u20ac]\s?\d|\b\d+\+?\s(?:users|customers|clients|projects|students|"
    r"patients|hours|members|people|reports|candidates|leads|orders|accounts|models|apps)\b",
    re.I,
)


def split_sections(text: str) -> dict:
    """Split a resume into Summary / Skills / Experience / Projects / Education."""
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


def resume_checks(text: str, sections: dict):
    """Simple checks that applicant tracking systems and recruiters care about."""
    words = len(text.split())
    numbers = len(QUANT_PATTERN.findall(text))
    return [
        ("Text can be read from the file", words > 100,
         "Very little text was found. If your PDF is a scan or an image, export it as a text PDF."),
        ("Email address found", bool(re.search(r"[\w\.\-]+@[\w\.\-]+\.\w+", text)),
         "Put your email near the top as plain text."),
        ("Phone number found", bool(re.search(r"\+?\d[\d\s\-\(\)]{8,}\d", text)),
         "Add a phone number as plain text."),
        ("LinkedIn, GitHub or portfolio link found",
         bool(re.search(r"linkedin\.com|github\.com|behance\.net|portfolio", text, re.I)),
         "Add a link to your profile or work. Recruiters click these."),
        ("Standard section headings found (3 or more)", len(sections) >= 3,
         "Use plain headings such as Skills, Experience, Projects and Education."),
        ("Results backed by numbers (3 or more)", numbers >= 3,
         "Add figures to your bullets, such as percentages, counts, hours saved or money handled."),
        ("Length between 250 and 1000 words", 250 <= words <= 1000,
         f"Your resume has {words} words. Aim for one or two pages."),
    ]


def scan_resume(raw: str) -> dict:
    text = clean_text(raw)
    terms = set(analyze(text))
    ranked = rank_sectors(terms)
    sections = split_sections(text)
    top_name, _, top_hits = ranked[0]
    return {
        "text": text,
        "terms": terms,
        "ranked": ranked,
        "detected": top_name,
        "clear": len(top_hits) >= 3,
        "sections": sections,
        "checks": resume_checks(text, sections),
    }


# --------------------------------------------------------------------------
# Job description matching
# --------------------------------------------------------------------------

SKILL_BOOST = 3.0


def is_skill(term: str) -> bool:
    return term in ALL_VOCAB or (" " in term and all(p in ALL_VOCAB for p in term.split()))


def make_vectorizer(ngram_range):
    return TfidfVectorizer(analyzer=lambda text: analyze(text, ngram_range), sublinear_tf=True)


def text_similarity(resume: str, jd: str, ngram_range) -> float:
    matrix = make_vectorizer(ngram_range).fit_transform([resume, jd])
    return float(cosine_similarity(matrix[0], matrix[1])[0][0])


def prune_redundant(rows):
    """Drop a single word when a phrase containing it has the same status."""
    phrases = {r["keyword"]: r["in_resume"] for r in rows if " " in r["keyword"]}
    kept = []
    for row in rows:
        word = row["keyword"]
        if " " not in word and any(
            word in phrase.split() and status == row["in_resume"] for phrase, status in phrases.items()
        ):
            continue
        kept.append(row)
    return kept


def jd_keywords(jd: str, resume: str, ngram_range, top_n: int):
    """Top job-description terms, flagged if the resume has them."""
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
    return prune_redundant(candidates[: top_n * 3])[:top_n], analyzer


def section_coverage(sections: dict, keywords: list, analyzer) -> pd.DataFrame:
    wanted = [k["keyword"] for k in keywords]
    rows = []
    for name, body in sections.items():
        found = set(analyzer(body))
        hits = sum(1 for w in wanted if w in found)
        rows.append({"section": name, "coverage": round(100 * hits / max(len(wanted), 1))})
    return pd.DataFrame(rows, columns=["section", "coverage"])


def run_match(scan: dict, jd_raw: str, ngram_range, top_n: int) -> dict:
    resume, jd = scan["text"], clean_text(jd_raw)
    keywords, analyzer = jd_keywords(jd, resume, ngram_range, top_n)
    if not keywords:
        raise ValueError("No usable keywords were found in the job description.")

    coverage = sum(k["in_resume"] for k in keywords) / len(keywords)
    similarity = text_similarity(resume, jd, ngram_range)
    # Raw cosine similarity for a resume and a job post is usually low, so it is
    # scaled (0.4 and above counts as full marks) before blending.
    score = round(100 * (0.6 * coverage + 0.4 * min(similarity / 0.4, 1.0)))
    return {
        "score": score,
        "coverage": round(100 * coverage),
        "similarity": round(100 * similarity),
        "keywords": keywords,
        "sections": section_coverage(scan["sections"], keywords, analyzer),
        "jd": jd_raw,
    }


# --------------------------------------------------------------------------
# Presentation helpers
# --------------------------------------------------------------------------

FOUND = "#047857"
BUILD = "#C2410C"
MISS = "#BE123C"
INDIGO = "#4F46E5"
SKY = "#0E7490"
SLATE = "#475569"

FIELD_STYLE = {
    "Software Engineering": ("💻", "#6366F1"),
    "Data Science & AI": ("📊", "#7C3AED"),
    "Finance & Accounting": ("💰", "#059669"),
    "Marketing & Sales": ("📣", "#EA580C"),
    "Human Resources": ("🤝", "#DB2777"),
    "Healthcare & Life Sciences": ("🩺", "#DC2626"),
    "Core Engineering": ("⚙️", "#0284C7"),
    "Design & Creative": ("🎨", "#C026D3"),
    "Operations & Supply Chain": ("📦", "#D97706"),
    "Education & Training": ("🎓", "#0D9488"),
}


def score_color(score: int) -> str:
    return FOUND if score >= 70 else BUILD if score >= 45 else MISS


def verdict(score: int, missing: int) -> str:
    if score >= 70:
        return "Strong match 🎉"
    if score >= 45:
        return f"Getting there 💪 {missing} gaps to close"
    return "Needs tailoring ✍️"


def chips(words, color: str, fmt: bool = True) -> str:
    return "".join(
        f'<span class="chip" style="background:{color}">{html.escape(pretty(w) if fmt else w)}</span>'
        for w in words
    )


def highlight_jd(jd: str, keywords: list) -> str:
    """The job description as HTML, marking found and missing keywords."""
    status = {k["keyword"].lower(): k["in_resume"] for k in keywords}
    ordered = sorted(status, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![\w+#])(" + "|".join(re.escape(w) for w in ordered) + r")(?:s|es)?(?![\w+#])",
        re.IGNORECASE,
    )

    def mark(match):
        css = "hit" if status[match.group(1).lower()] else "miss"
        return f'<mark class="{css}">{match.group(0)}</mark>'

    return pattern.sub(mark, html.escape(jd)).replace("\n", "<br>")


def job_search_url(role: str, company: str = "") -> str:
    return "https://www.linkedin.com/jobs/search/?keywords=" + quote_plus(f"{role} {company}".strip())


def build_report(scan: dict, result: dict) -> str:
    skills = found_skills(scan["terms"], result["sector"])
    lines = [
        "RESUME MATCH REPORT",
        "",
        f"Field: {result['sector']}",
        "",
        "Skills found in your field:",
        *[f"  + {pretty(s)}" for s in skills["field"]],
        "",
        "Skills worth building for this field:",
        *[f"  - {pretty(s)}" for s in SECTORS[result["sector"]]["vocab"] if s not in scan["terms"]][:12],
    ]
    match = result.get("match")
    if match:
        lines += [
            "",
            f"Match with the job description: {match['score']}%",
            "Missing keywords:",
            *[f"  - {pretty(k['keyword'])}" for k in match["keywords"] if not k["in_resume"]],
        ]
    return "\n".join(lines)


def stat(label: str, value) -> str:
    return (f'<div class="stat"><div class="stat-num">{value}</div>'
            f'<div class="stat-label">{html.escape(label)}</div></div>')


def stepper(current: int) -> str:
    labels = ["Upload", "Check", "Results"]
    parts = []
    for i, label in enumerate(labels, start=1):
        state = "done" if i < current else "on" if i == current else ""
        parts.append(f'<span class="step {state}"><b>{i}</b> {label}</span>')
    return '<div class="stepper">' + "".join(parts) + "</div>"


def fit_card(title: str, subtitle: str, fit: int, hit: list, miss: list, url: str, label: str) -> str:
    sub = f'<div class="fit-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    return (
        '<div class="fit-card">'
        f'<div class="fit-top"><div><div class="fit-title">{html.escape(title)}</div>{sub}</div>'
        f'<a class="fit-link" href="{html.escape(url)}" target="_blank" rel="noopener">{label}</a></div>'
        f'<div class="bar"><span style="width:{fit}%"></span></div>'
        f'<div class="fit-pct">{fit}% match</div>'
        f'<div>{chips(hit, FOUND)}{chips(miss, SLATE)}</div>'
        "</div>"
    )


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=DM+Sans:wght@400;500;700&display=swap');

html, body, .stApp, .stMarkdown, button, input, textarea, label { font-family: 'DM Sans', system-ui, sans-serif; }
h1, h2, h3, h4, .display { font-family: 'Bricolage Grotesque', system-ui, sans-serif !important; letter-spacing: -0.02em; }
h4 { margin: 1.1rem 0 .4rem 0 !important; }
.block-container { padding-top: 1.4rem; max-width: 1100px; }

.stApp {
  background:
    radial-gradient(900px 420px at 92% -8%, #FFE4F1 0%, transparent 60%),
    radial-gradient(800px 420px at -8% 6%, #E9E4FF 0%, transparent 58%),
    #FFFFFF;
}

/* top bar */
.brand { font-family: 'Bricolage Grotesque', system-ui, sans-serif; font-size: 1.5rem; font-weight: 800; padding-top: .2rem; }
.brand span { background: linear-gradient(110deg, #7C3AED, #DB2777 60%, #F97316);
              -webkit-background-clip: text; background-clip: text; color: transparent; }

/* buttons */
.stButton > button, [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"] {
  border-radius: 999px !important; font-weight: 700 !important; padding: .5rem 1.3rem !important; }
.stButton > button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
  background: #fff !important; color: #4C1D95 !important; border: 2px solid #DDD6FE !important; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(110deg, #7C3AED, #DB2777 62%, #F97316) !important;
  color: #fff !important; border: 0 !important; box-shadow: 0 8px 22px rgba(219, 39, 119, .28) !important; }
.stButton > button:disabled { opacity: .45; }

/* hero */
.hero { position: relative; overflow: hidden; border-radius: 30px; padding: 2.6rem 2.4rem 2.2rem 2.4rem;
        background: linear-gradient(120deg, #6D28D9 0%, #DB2777 58%, #F97316 100%); color: #fff; margin-bottom: 1.1rem; }
.hero::before { content: ""; position: absolute; width: 340px; height: 340px; border-radius: 50%;
                right: -80px; top: -120px; background: rgba(255,255,255,.13); }
.hero::after { content: ""; position: absolute; width: 190px; height: 190px; border-radius: 50%;
               right: 140px; bottom: -110px; background: rgba(253,224,71,.30); }
.hero-title { position: relative; z-index: 1; font-family: 'Bricolage Grotesque', system-ui, sans-serif;
              font-size: 3.1rem; font-weight: 800; line-height: 1.05; max-width: 15ch; margin-bottom: .7rem; }
.hero-sub { position: relative; z-index: 1; font-size: 1.1rem; max-width: 42ch; opacity: .95; line-height: 1.5; margin-bottom: 1.3rem; }
.hero-demo { position: relative; z-index: 1; font-size: 1rem; }
.hero-demo mark.hit, .hero-demo mark.miss { font-weight: 700; margin-right: .5rem; padding: 2px 9px; }
.hero-demo mark.miss { color: #fff; text-decoration-color: #FDE047; }

/* cards */
.mini { border-radius: 18px; padding: 1.1rem 1.2rem; background: #fff; border: 2px solid #EDE9FE; height: 100%; }
.mini-emoji { font-size: 1.8rem; margin-bottom: .2rem; }
.mini-title { font-family: 'Bricolage Grotesque', system-ui, sans-serif; font-weight: 800; font-size: 1.15rem; }
.mini-text { opacity: .75; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 22px !important; border: 2px solid #EDE9FE !important;
  background: #fff; box-shadow: 0 12px 34px rgba(124, 58, 237, .08); }
[data-testid="stExpander"] { border-radius: 16px !important; border: 2px solid #EDE9FE !important; background: #fff; }
[data-testid="stFileUploaderDropzone"] { border: 2px dashed #C4B5FD !important; border-radius: 16px !important; background: #FAF7FF !important; }
textarea { border-radius: 14px !important; }
.stTabs [data-baseweb="tab"] { font-weight: 700; font-size: 1.02rem; }

/* stepper */
.stepper { display: flex; gap: .5rem; margin: .2rem 0 1.1rem 0; flex-wrap: wrap; }
.step { padding: .35rem 1rem; border-radius: 999px; background: #F3F0FF; color: #6B5CA5; font-weight: 700; font-size: .95rem; }
.step b { display: inline-block; width: 1.5rem; height: 1.5rem; line-height: 1.5rem; text-align: center;
          border-radius: 50%; background: #fff; margin-right: .3rem; }
.step.on { background: linear-gradient(110deg, #7C3AED, #DB2777); color: #fff; }
.step.on b { color: #7C3AED; }
.step.done { background: #D1FAE5; color: #065F46; }

/* chips and highlights */
.chip { color: #fff; padding: 4px 12px; border-radius: 999px; margin: 3px 5px 3px 0; display: inline-block; font-size: .87rem; font-weight: 500; }
.chip.big { font-size: 1rem; padding: 6px 16px; }
mark.hit { background: #BEF264; color: #1A2E05; padding: 0 4px; border-radius: 4px; }
mark.miss { background: transparent; color: inherit; text-decoration: underline wavy #E11D48; text-underline-offset: 4px; }
.jd-view { line-height: 1.75; max-width: 75ch; max-height: 420px; overflow: auto; padding: .2rem; font-size: .96rem; }
.legend { font-size: .9rem; opacity: .8; margin-bottom: .4rem; }
.field-pill { display: inline-block; color: #fff; font-family: 'Bricolage Grotesque', system-ui, sans-serif;
              font-size: 1.35rem; font-weight: 800; padding: .45rem 1.1rem; border-radius: 16px; margin-bottom: .6rem; }
.empty { opacity: .7; padding: .6rem 0; }
.fine { opacity: .6; font-size: .88rem; margin-top: 1rem; }

/* results header */
.res-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 1rem;
            border-radius: 26px; padding: 1.3rem 1.6rem; margin-bottom: 1rem; color: #fff;
            background: linear-gradient(115deg, var(--a), #DB2777 120%); }
.res-left { display: flex; align-items: center; gap: .9rem; }
.res-emoji { font-size: 2.4rem; background: rgba(255,255,255,.22); border-radius: 18px; padding: .3rem .6rem; }
.res-label { opacity: .85; font-size: .95rem; }
.res-field { font-family: 'Bricolage Grotesque', system-ui, sans-serif; font-size: 1.7rem; font-weight: 800; line-height: 1.1; }
.res-stats { display: flex; gap: .7rem; }
.stat { background: rgba(255,255,255,.2); border-radius: 16px; padding: .5rem 1.1rem; text-align: center; min-width: 96px; }
.stat-num { font-family: 'Bricolage Grotesque', system-ui, sans-serif; font-size: 1.8rem; font-weight: 800; line-height: 1.1; }
.stat-label { font-size: .85rem; opacity: .92; }

/* match ring */
.ring-wrap { position: relative; width: 190px; height: 190px; margin: .4rem auto .8rem auto; }
.ring { position: absolute; inset: 0; border-radius: 50%;
        background: conic-gradient(from 0deg, #7C3AED 0%, #DB2777 calc(var(--p) * .55%), #F97316 calc(var(--p) * 1%), rgba(124,58,237,.13) 0);
        -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 18px), #000 calc(100% - 17px));
        mask: radial-gradient(farthest-side, transparent calc(100% - 18px), #000 calc(100% - 17px)); }
.ring-num { position: absolute; inset: 0; display: grid; place-items: center;
            font-family: 'Bricolage Grotesque', system-ui, sans-serif; font-size: 2.9rem; font-weight: 800; }
.verdict { text-align: center; font-size: 1.15rem; font-weight: 700; margin-bottom: .8rem; }

/* role and employer cards */
.fit-card { border-radius: 18px; border: 2px solid #EDE9FE; background: #fff; padding: 1rem 1.2rem; margin-bottom: .8rem; }
.fit-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; }
.fit-title { font-family: 'Bricolage Grotesque', system-ui, sans-serif; font-weight: 800; font-size: 1.15rem; }
.fit-sub { opacity: .7; font-size: .9rem; }
.fit-link { white-space: nowrap; text-decoration: none !important; font-weight: 700; font-size: .9rem; color: #fff !important;
            padding: .35rem .95rem; border-radius: 999px; background: linear-gradient(110deg, #7C3AED, #DB2777); }
.bar { height: 10px; border-radius: 999px; background: #F1ECFF; margin: .7rem 0 .25rem 0; overflow: hidden; }
.bar span { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, #7C3AED, #DB2777, #F97316); }
.fit-pct { font-size: .85rem; opacity: .75; margin-bottom: .3rem; }

/* improve tab */
.okpill { display: inline-block; background: #D1FAE5; color: #065F46; border-radius: 999px; padding: 4px 12px;
          margin: 3px 5px 3px 0; font-size: .87rem; font-weight: 500; }
.warn { border-left: 5px solid #F97316; background: #FFF7ED; border-radius: 12px; padding: .6rem .9rem; margin: .45rem 0; }
</style>
"""

# --------------------------------------------------------------------------
# App pages
# --------------------------------------------------------------------------


def go(page: str):
    st.session_state["page"] = page


def nav():
    page = st.session_state.get("page", "home")
    cols = st.columns([4, 1, 1, 1])
    cols[0].markdown('<div class="brand">🎯 <span>Resume Match</span></div>', unsafe_allow_html=True)
    cols[1].button("Home", key="nav_home", on_click=go, args=("home",),
                   type="primary" if page == "home" else "secondary")
    cols[2].button("Upload", key="nav_upload", on_click=go, args=("upload",),
                   type="primary" if page == "upload" else "secondary")
    cols[3].button("Results", key="nav_results", on_click=go, args=("results",),
                   type="primary" if page == "results" else "secondary",
                   disabled="result" not in st.session_state)
    st.write("")


def page_home():
    st.markdown(
        '<div class="hero">'
        '<div class="hero-title">See where your resume fits.</div>'
        '<div class="hero-sub">Drop in your resume. Get your skills, your gaps, and the roles and employers to aim for.</div>'
        '<div class="hero-demo"><mark class="hit">Python</mark><mark class="hit">SQL</mark>'
        '<mark class="hit">Git</mark><mark class="miss">Docker</mark><mark class="miss">AWS</mark></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.button("Scan my resume ✨", key="home_cta", type="primary", on_click=go, args=("upload",))
    st.write("")

    cards = [
        ("📄", "Upload", "A PDF or pasted text."),
        ("🔍", "See", "Your field, skills and gaps."),
        ("🚀", "Aim", "Roles and employers that fit."),
    ]
    for col, (emoji, title, text) in zip(st.columns(3, gap="medium"), cards):
        col.markdown(
            f'<div class="mini"><div class="mini-emoji">{emoji}</div>'
            f'<div class="mini-title">{title}</div><div class="mini-text">{text}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("#### Works for 10 fields")
    field_chips = "".join(
        f'<span class="chip big" style="background:{color}">{emoji} {html.escape(name)}</span>'
        for name, (emoji, color) in FIELD_STYLE.items()
    )
    st.markdown(field_chips, unsafe_allow_html=True)
    st.markdown('<div class="fine">Your resume stays in this session. The app does not save it.</div>',
                unsafe_allow_html=True)


def load_sample_jd():
    st.session_state["jd_text"] = SECTORS[st.session_state["sector"]]["jd"]


def read_resume(uploaded, pasted: str) -> str:
    if uploaded is not None:
        return extract_pdf_text(uploaded)
    return pasted.strip()


def do_scan():
    """Runs before the page redraws, so every part of the page sees the new scan."""
    st.session_state.pop("scan_error", None)
    try:
        raw = read_resume(st.session_state.get("resume_file"), st.session_state.get("resume_paste", ""))
    except Exception:
        st.session_state["scan_error"] = "This PDF could not be opened. Export it again, or paste the text instead."
        return
    if not raw:
        st.session_state["scan_error"] = "No resume text found. Upload a text-based PDF (not a scan), or paste the text."
        return
    scan = scan_resume(raw)
    st.session_state["scan"] = scan
    st.session_state["sector"] = scan["detected"]
    st.session_state["sector_widget"] = scan["detected"]
    st.session_state.pop("result", None)


def page_upload():
    scan = st.session_state.get("scan")
    st.markdown(stepper(2 if scan else 1), unsafe_allow_html=True)
    names = list(SECTORS)

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### 📄 Your resume")
            st.file_uploader("Resume PDF", type=["pdf"], key="resume_file", label_visibility="collapsed")
            if "resume_paste" not in st.session_state:
                st.session_state["resume_paste"] = ""
            with st.expander("Or paste text"):
                st.text_area("Resume text", key="resume_paste", height=170, label_visibility="collapsed")
            st.button("Scan resume 🔍", key="scan_btn", type="primary", on_click=do_scan)
            if st.session_state.get("scan_error"):
                st.error(st.session_state["scan_error"])

    with right:
        with st.container(border=True):
            st.markdown("#### 🔍 Your field")
            if not scan:
                st.markdown('<div class="empty">Scan your resume to see your field and skills here.</div>',
                            unsafe_allow_html=True)
            else:
                head = st.container()
                if "sector_widget" not in st.session_state:
                    st.session_state["sector_widget"] = st.session_state["sector"]
                with st.expander("Not right? Change field"):
                    st.selectbox("Field", names, key="sector_widget", label_visibility="collapsed")
                st.session_state["sector"] = st.session_state["sector_widget"]
                sector = st.session_state["sector"]
                emoji, color = FIELD_STYLE[sector]
                skills = found_skills(scan["terms"], sector)
                with head:
                    st.markdown(f'<span class="field-pill" style="background:{color}">{emoji} {html.escape(sector)}</span>',
                                unsafe_allow_html=True)
                    if not scan["clear"]:
                        st.warning("We couldn't clearly tell your field. Pick the closest one below.")
                    st.markdown(chips((skills["field"] + skills["other"])[:12], FOUND)
                                or '<div class="empty">No skills recognised yet.</div>', unsafe_allow_html=True)

    if scan:
        st.write("")
        with st.expander("➕ Add a job description (optional)", expanded=bool(st.session_state.get("jd_text"))):
            if "jd_text" not in st.session_state:
                st.session_state["jd_text"] = st.session_state.get("jd_saved", "")
            st.text_area("Job description", key="jd_text", height=200, label_visibility="collapsed",
                         placeholder="Paste a job description to get a match score.")
            st.button("Try a sample job", key="sample_btn", on_click=load_sample_jd)
        if st.button("Show my results 🚀", key="results_btn", type="primary"):
            jd = st.session_state.get("jd_text", "").strip()
            result = {"sector": st.session_state["sector"], "match": None}
            if jd and len(jd.split()) < 30:
                st.error("That job description is too short. Paste the full posting (at least 30 words), or clear it.")
                return
            if jd:
                ngram = (1, 1) if st.session_state.get("match_mode") == "Single words" else (1, 2)
                try:
                    result["match"] = run_match(scan, jd, ngram, st.session_state.get("top_n", 25))
                except ValueError as err:
                    st.error(str(err))
                    return
            st.session_state["jd_saved"] = jd
            st.session_state["result"] = result
            go("results")
            st.rerun()


def render_skills_tab(scan: dict, sector: str):
    skills = found_skills(scan["terms"], sector)
    st.markdown(f"#### ✅ In your field ({len(skills['field'])} of {len(SECTORS[sector]['vocab'])})")
    st.markdown(chips(skills["field"], FOUND) or '<div class="empty">No skills for this field were recognised.</div>',
                unsafe_allow_html=True)
    if skills["other"]:
        st.markdown(f"#### 🔀 Also useful ({len(skills['other'])})")
        st.markdown(chips(skills["other"], INDIGO), unsafe_allow_html=True)
    if skills["soft"]:
        st.markdown(f"#### 💬 People skills ({len(skills['soft'])})")
        st.markdown(chips(skills["soft"], SKY), unsafe_allow_html=True)
    st.caption("Matched against a built-in skill list for each field.")


def render_match_tab(match: dict):
    kws = match["keywords"]
    matched = [k["keyword"] for k in kws if k["in_resume"]]
    missing = [k["keyword"] for k in kws if not k["in_resume"]]

    left, right = st.columns([1, 1.5], gap="large")
    with left:
        st.markdown(
            f'<div class="ring-wrap"><div class="ring" style="--p:{match["score"]}"></div>'
            f'<div class="ring-num">{match["score"]}%</div></div>'
            f'<div class="verdict" style="color:{score_color(match["score"])}">{verdict(match["score"], len(missing))}</div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(f"#### ✅ In your resume ({len(matched)})")
        st.markdown(chips(matched, FOUND) or '<div class="empty">None yet.</div>', unsafe_allow_html=True)
        st.markdown(f"#### ❌ Missing ({len(missing)})")
        st.markdown(chips(missing, MISS) or '<div class="empty">Nothing missing.</div>', unsafe_allow_html=True)

    st.markdown("#### The job, marked up")
    st.markdown(
        '<div class="legend"><mark class="hit">Highlighted</mark> is in your resume. '
        '<mark class="miss">Underlined</mark> is missing.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="jd-view">{highlight_jd(match["jd"], kws)}</div>', unsafe_allow_html=True)

    with st.expander("More detail"):
        m1, m2 = st.columns(2)
        m1.metric("Keyword coverage", f"{match['coverage']}%", help="Share of the job's top keywords found in your resume.")
        m2.metric("Text similarity", f"{match['similarity']}%", help="TF-IDF cosine similarity of the full texts.")
        if not match["sections"].empty:
            chart = (
                alt.Chart(match["sections"]).mark_bar(color="#7C3AED", cornerRadiusEnd=6)
                .encode(
                    x=alt.X("coverage:Q", title="Job keywords found in section (%)", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("section:N", sort="-x", title=None),
                    tooltip=["section", "coverage"],
                )
                .properties(height=max(120, 44 * len(match["sections"])))
            )
            st.altair_chart(chart)
        df = pd.DataFrame(kws).rename(columns={"in_resume": "status"})
        df["keyword"] = df["keyword"].map(pretty)
        df["status"] = df["status"].map({True: "In resume", False: "Missing"})
        chart = (
            alt.Chart(df).mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("weight:Q", title="Importance in the job description"),
                y=alt.Y("keyword:N", sort="-x", title=None),
                color=alt.Color("status:N", scale=alt.Scale(domain=["In resume", "Missing"], range=[FOUND, MISS]),
                                legend=alt.Legend(title=None, orient="bottom")),
                tooltip=["keyword", "status", alt.Tooltip("weight:Q", format=".3f")],
            )
            .properties(height=max(240, 24 * len(df)))
        )
        st.altair_chart(chart)
        st.download_button("Download keywords as CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name="keyword_gaps.csv", mime="text/csv")


def render_improve_tab(scan: dict, result: dict):
    sector = result["sector"]
    terms = scan["terms"]

    st.markdown("#### 🌱 Skills to build")
    to_build = [v for v in SECTORS[sector]["vocab"] if v not in terms][:10]
    st.markdown(chips(to_build, BUILD) or '<div class="empty">You already show the most common skills here.</div>',
                unsafe_allow_html=True)
    st.caption("Add only what you have really used, ideally inside a bullet that shows how.")

    best = rank_by_overlap(SECTORS[sector]["roles"], terms)[0]
    if best["miss"]:
        st.markdown(f"#### 🎯 To fit {best['name']}")
        st.markdown(chips(best["miss"], BUILD), unsafe_allow_html=True)

    match = result.get("match")
    if match:
        st.markdown("#### 🧩 For your job description")
        top_missing = [k["keyword"] for k in match["keywords"] if not k["in_resume"]][:8]
        st.markdown(chips(top_missing, MISS) or '<div class="empty">Top keywords are covered.</div>',
                    unsafe_allow_html=True)

    st.markdown("#### 🧰 Resume checks")
    passed = [label for label, ok, _ in scan["checks"] if ok]
    failed = [(label, tip) for label, ok, tip in scan["checks"] if not ok]
    st.markdown(
        "".join(f'<span class="okpill">✅ {html.escape(label)}</span>' for label in passed)
        + "".join(f'<div class="warn">⚠️ <b>{html.escape(label)}</b><br>{html.escape(tip)}</div>' for label, tip in failed),
        unsafe_allow_html=True,
    )
    st.write("")
    st.download_button("Download report", build_report(scan, result),
                       file_name="resume_match_report.txt", mime="text/plain")


def render_companies_tab(scan: dict, sector: str):
    terms = scan["terms"]
    roles = rank_by_overlap(SECTORS[sector]["roles"], terms)

    st.markdown("#### 🎯 Roles that fit")
    st.markdown("".join(
        fit_card(r["name"], "", r["fit"], r["hit"], r["miss"], job_search_url(r["name"]), "Search jobs")
        for r in roles
    ), unsafe_allow_html=True)

    st.markdown("#### 🏢 Employers to look at")
    region = st.radio("Show", ["All employers", "India-headquartered only"], horizontal=True,
                      key="region", label_visibility="collapsed")
    companies = SECTORS[sector]["companies"]
    if region != "All employers":
        companies = [c for c in companies if c["india"]]
    st.caption("Well-known employers in this field, ranked by skill overlap. Not a list of current openings.")
    top_role = roles[0]["name"]
    st.markdown("".join(
        fit_card(c["name"], c["kind"], c["fit"], c["hit"], c["miss"],
                 job_search_url(top_role, c["name"]), "Search roles")
        for c in rank_by_overlap(companies, terms)
    ), unsafe_allow_html=True)


def page_results():
    scan, result = st.session_state.get("scan"), st.session_state.get("result")
    if not scan or not result:
        st.markdown('<div class="empty">Scan a resume first to see your results.</div>', unsafe_allow_html=True)
        st.button("Go to upload", on_click=go, args=("upload",), type="primary")
        return

    st.markdown(stepper(3), unsafe_allow_html=True)
    sector = result["sector"]
    emoji, color = FIELD_STYLE[sector]
    skills = found_skills(scan["terms"], sector)
    stats = stat("skills found", len(skills["field"]) + len(skills["other"]))
    if result["match"]:
        stats += stat("job match", f"{result['match']['score']}%")
    st.markdown(
        f'<div class="res-head" style="--a:{color}"><div class="res-left"><div class="res-emoji">{emoji}</div>'
        f'<div><div class="res-label">Your field</div><div class="res-field">{html.escape(sector)}</div></div></div>'
        f'<div class="res-stats">{stats}</div></div>',
        unsafe_allow_html=True,
    )

    labels = (["Skills", "Job match", "Improve", "Roles & employers"] if result["match"]
              else ["Skills", "Improve", "Roles & employers"])
    tabs = dict(zip(labels, st.tabs(labels)))
    with tabs["Skills"]:
        render_skills_tab(scan, sector)
    if result["match"]:
        with tabs["Job match"]:
            render_match_tab(result["match"])
    with tabs["Improve"]:
        render_improve_tab(scan, result)
    with tabs["Roles & employers"]:
        render_companies_tab(scan, sector)
    if not result["match"]:
        st.caption("Want a match score for a specific job? Go to Upload and add a job description.")


def main():
    st.set_page_config(page_title="Resume Match", page_icon="🎯", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.header("Settings")
        st.radio("Match job descriptions on", ["Single words", "Words and phrases"], index=1, key="match_mode",
                 help="Phrases catch terms like 'machine learning' or 'lesson planning'.")
        st.slider("Keywords to check", 10, 40, 25, step=5, key="top_n")
        with st.expander("How is the match score worked out?"):
            st.markdown(
                "- The job description is scanned for its most important terms using TF-IDF, and skills "
                "from the field lists count extra.\n"
                "- **Keyword coverage** is the share of those terms found in your resume.\n"
                "- **Text similarity** is the cosine similarity between both full texts.\n"
                "- The overall score is 60% coverage and 40% similarity.\n\n"
                "It's a guide to wording, not a prediction of any recruiter's decision."
            )

    st.session_state.setdefault("page", "home")
    nav()
    {"home": page_home, "upload": page_upload, "results": page_results}[st.session_state["page"]]()


if __name__ == "__main__":
    main()
