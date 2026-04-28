"""
generate_sample_data.py
Generates 30+ diverse sample resumes (PDF) and 5+ job descriptions (TXT).
Run once before using the RAG system.
"""

import os, json, random
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable

# ── Config ────────────────────────────────────────────────────────────────────
RESUMES_DIR = Path(__file__).parent / "resumes"
JD_DIR      = Path(__file__).parent / "job_descriptions"
RESUMES_DIR.mkdir(exist_ok=True)
JD_DIR.mkdir(exist_ok=True)

random.seed(42)

# ── Sample Data Pools ─────────────────────────────────────────────────────────
FIRST_NAMES = ["Aarav","Priya","Rohan","Sneha","Vikram","Ananya","Arjun","Divya",
                "Kiran","Meera","Sahil","Tanvi","Nikhil","Pooja","Rahul","Simran",
                "Aditya","Kavya","Manish","Riya","John","Sarah","Michael","Emily",
                "David","Jessica","James","Ashley","Robert","Jennifer","Liam","Mia"]

LAST_NAMES  = ["Sharma","Patel","Singh","Kumar","Joshi","Gupta","Mehta","Verma",
                "Nair","Reddy","Iyer","Kapoor","Mishra","Trivedi","Bose",
                "Smith","Johnson","Williams","Brown","Jones","Garcia","Miller"]

ALL_SKILLS = {
    "data_science":  ["Python","R","Machine Learning","Deep Learning","TensorFlow","PyTorch",
                      "Scikit-learn","Pandas","NumPy","Data Visualization","SQL","Statistics",
                      "NLP","Computer Vision","Feature Engineering","MLOps","Spark","Hadoop"],
    "web_dev":       ["JavaScript","TypeScript","React","Angular","Vue.js","Node.js","Express",
                      "HTML","CSS","REST APIs","GraphQL","MongoDB","PostgreSQL","Docker",
                      "Kubernetes","AWS","Git","Redux","Next.js","Tailwind CSS"],
    "devops":        ["Docker","Kubernetes","Terraform","Ansible","Jenkins","CI/CD","AWS",
                      "GCP","Azure","Linux","Bash","Python","Monitoring","Prometheus","Grafana",
                      "Helm","ArgoCD","GitOps","Nginx","Vault"],
    "backend":       ["Java","Spring Boot","Python","Django","FastAPI","Go","Microservices",
                      "REST APIs","gRPC","Kafka","RabbitMQ","Redis","PostgreSQL","MySQL",
                      "Docker","Kubernetes","AWS","Design Patterns","JUnit","Maven"],
    "mobile":        ["Flutter","React Native","Swift","Kotlin","Android","iOS","Firebase",
                      "REST APIs","SQLite","UI/UX","Dart","Java","Xcode","App Store","Play Store"],
    "data_eng":      ["Apache Spark","Kafka","Airflow","dbt","Snowflake","BigQuery","Redshift",
                      "Python","SQL","ETL","Data Modeling","AWS","GCP","Delta Lake","Flink"],
    "cybersecurity": ["Penetration Testing","Network Security","SIEM","Incident Response",
                      "Python","Bash","Wireshark","Metasploit","OWASP","ISO 27001","SOC",
                      "Vulnerability Assessment","Firewalls","IAM","Cryptography"],
    "pm":            ["Product Roadmap","Agile","Scrum","JIRA","Stakeholder Management",
                      "User Stories","A/B Testing","Data Analysis","SQL","Figma",
                      "Go-to-Market Strategy","KPIs","OKRs","Customer Research","PRDs"],
}

UNIVERSITIES = [
    "IIT Delhi","IIT Bombay","IIT Madras","NIT Trichy","BITS Pilani",
    "Delhi University","Pune University","VIT Vellore","MIT","Stanford University",
    "Carnegie Mellon University","University of Michigan","Georgia Tech",
    "Bangalore University","Anna University","IIIT Hyderabad","Jadavpur University",
]

DEGREES = ["B.Tech","B.E.","M.Tech","M.S.","B.Sc","M.Sc","MBA","B.Com + MBA"]
FIELDS  = ["Computer Science","Information Technology","Electronics","Data Science",
           "Electrical Engineering","Mathematics","Software Engineering"]

COMPANIES = ["Google","Microsoft","Amazon","Infosys","TCS","Wipro","Accenture",
             "Flipkart","Zomato","Swiggy","Razorpay","CRED","PhonePe","Paytm",
             "Uber","Meta","IBM","Oracle","Salesforce","HCL Technologies",
             "Thoughtworks","Freshworks","Zoho","MakeMyTrip","OYO","Byju's"]

ROLES = {
    "data_science":  ["Data Scientist","ML Engineer","AI Researcher","Data Analyst","ML Intern"],
    "web_dev":       ["Frontend Developer","Full Stack Developer","UI Engineer","Web Developer"],
    "devops":        ["DevOps Engineer","SRE","Platform Engineer","Cloud Engineer"],
    "backend":       ["Backend Developer","Software Engineer","Java Developer","API Developer"],
    "mobile":        ["Mobile Developer","Android Developer","iOS Developer","Flutter Dev"],
    "data_eng":      ["Data Engineer","Pipeline Engineer","Analytics Engineer","ETL Developer"],
    "cybersecurity": ["Security Engineer","Penetration Tester","SOC Analyst","Security Analyst"],
    "pm":            ["Product Manager","Associate PM","Senior PM","Product Lead"],
}

CERTS = ["AWS Certified","Google Cloud Professional","Azure Fundamentals",
         "Certified Kubernetes Administrator","PMP","Scrum Master (CSM)",
         "TensorFlow Developer Certificate","MongoDB Certified","Oracle Java SE",
         "CompTIA Security+","CEH","CISSP"]

# ── PDF Generator ─────────────────────────────────────────────────────────────
def make_styles():
    styles = getSampleStyleSheet()
    name_style  = ParagraphStyle("Name", fontSize=16, fontName="Helvetica-Bold",
                                  spaceAfter=4, textColor=colors.HexColor("#1a237e"))
    head_style  = ParagraphStyle("Head", fontSize=11, fontName="Helvetica-Bold",
                                  spaceAfter=4, spaceBefore=8,
                                  textColor=colors.HexColor("#283593"))
    body_style  = ParagraphStyle("Body", fontSize=9, fontName="Helvetica",
                                  spaceAfter=2, leading=13)
    sub_style   = ParagraphStyle("Sub", fontSize=9, fontName="Helvetica-Oblique",
                                  spaceAfter=2, textColor=colors.grey)
    return name_style, head_style, body_style, sub_style

def section(title, style):
    return [HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#283593")),
            Paragraph(title.upper(), style), Spacer(1, 2)]

def generate_resume(idx: int):
    domain   = random.choice(list(ALL_SKILLS.keys()))
    fname    = random.choice(FIRST_NAMES)
    lname    = random.choice(LAST_NAMES)
    name     = f"{fname} {lname}"
    email    = f"{fname.lower()}.{lname.lower()}{random.randint(1,99)}@email.com"
    phone    = f"+91 {random.randint(70000,99999)}{random.randint(10000,99999)}"
    city     = random.choice(["Bangalore","Mumbai","Delhi","Hyderabad","Pune",
                               "Chennai","Kolkata","Noida","Gurgaon","Ahmedabad"])
    linkedin = f"linkedin.com/in/{fname.lower()}{lname.lower()}"
    github   = f"github.com/{fname.lower()}{random.randint(10,99)}"

    exp_years = random.randint(0, 12)
    skills    = random.sample(ALL_SKILLS[domain], min(10, len(ALL_SKILLS[domain])))
    extra_domain = random.choice([d for d in ALL_SKILLS if d != domain])
    skills   += random.sample(ALL_SKILLS[extra_domain], 3)

    uni    = random.choice(UNIVERSITIES)
    degree = random.choice(DEGREES)
    field  = random.choice(FIELDS)
    grad_yr = 2024 - exp_years - random.randint(0, 2)

    # Build work experience
    work_exp = []
    yr = 2024
    for j in range(min(exp_years // 2 + 1, 4)):
        dur = random.randint(1, 3)
        company = random.choice(COMPANIES)
        role    = random.choice(ROLES[domain])
        bullets = [
            f"Led development of {random.choice(['microservices','ML pipelines','dashboards','APIs','mobile features'])} improving {random.choice(['latency','accuracy','throughput','user retention'])} by {random.randint(15,60)}%.",
            f"Collaborated with cross-functional teams to deliver {random.choice(['product features','data models','automation workflows','security patches'])} on time.",
            f"Mentored {random.randint(1,5)} junior engineers and conducted {random.randint(5,30)} code reviews monthly.",
        ]
        work_exp.append({"role": role, "company": company,
                         "period": f"{yr-dur}–{yr}", "bullets": bullets})
        yr -= dur + random.randint(0,1)
        if yr < 2012: break

    certs = random.sample(CERTS, random.randint(0, 3))

    # ── Write PDF ────────────────────────────────────────────────────────────
    filepath = RESUMES_DIR / f"{fname.lower()}_{lname.lower()}_{idx:03d}.pdf"
    doc = SimpleDocTemplate(str(filepath), pagesize=letter,
                            leftMargin=0.75*inch, rightMargin=0.75*inch,
                            topMargin=0.75*inch, bottomMargin=0.75*inch)
    name_s, head_s, body_s, sub_s = make_styles()
    story = []

    # Header
    story += [Paragraph(name, name_s),
              Paragraph(f"{email} | {phone} | {city} | {linkedin} | {github}", body_s),
              Spacer(1, 6)]

    # Summary
    story += section("Professional Summary", head_s)
    exp_str = f"{exp_years} year{'s' if exp_years != 1 else ''}" if exp_years else "a recent graduate"
    story.append(Paragraph(
        f"Results-driven {random.choice(ROLES[domain])} with {exp_str} of experience "
        f"specializing in {', '.join(skills[:3])}. Passionate about building scalable solutions "
        f"and delivering measurable impact in fast-paced environments.", body_s))

    # Skills
    story += section("Technical Skills", head_s)
    story.append(Paragraph(f"<b>Core Skills:</b> {' | '.join(skills)}", body_s))

    # Experience
    if work_exp:
        story += section("Work Experience", head_s)
        for w in work_exp:
            story.append(Paragraph(f"<b>{w['role']}</b> — {w['company']}", body_s))
            story.append(Paragraph(w["period"], sub_s))
            for b in w["bullets"]:
                story.append(Paragraph(f"• {b}", body_s))
            story.append(Spacer(1, 4))

    # Education
    story += section("Education", head_s)
    story.append(Paragraph(f"<b>{degree} in {field}</b>", body_s))
    story.append(Paragraph(f"{uni} | {grad_yr}", sub_s))

    # Certifications
    if certs:
        story += section("Certifications", head_s)
        for c in certs:
            story.append(Paragraph(f"• {c}", body_s))

    # Projects
    story += section("Projects", head_s)
    proj_names = ["Resume Parser", "Stock Predictor", "Chat App", "E-Commerce Platform",
                  "Fraud Detection System", "Recommendation Engine", "CI/CD Pipeline",
                  "IoT Dashboard", "RAG Chatbot", "Kubernetes Operator"]
    for p in random.sample(proj_names, 2):
        story.append(Paragraph(f"<b>{p}</b>", body_s))
        story.append(Paragraph(
            f"Built using {', '.join(random.sample(skills, min(3,len(skills))))}. "
            f"Achieved {random.randint(85,99)}% accuracy / {random.randint(20,80)}% performance gain.", body_s))
        story.append(Spacer(1, 3))

    doc.build(story)
    return {
        "file": str(filepath),
        "name": name,
        "domain": domain,
        "skills": skills,
        "experience_years": exp_years,
        "education": f"{degree} in {field} from {uni}",
    }


# ── Job Descriptions ──────────────────────────────────────────────────────────
JOB_DESCRIPTIONS = [
    {
        "title": "Senior Data Scientist",
        "filename": "jd_senior_data_scientist.txt",
        "content": """
Job Title: Senior Data Scientist
Company: AnalyticsCo Pvt Ltd
Location: Bangalore, India (Hybrid)

About the Role:
We are looking for a Senior Data Scientist to lead our ML initiatives and build
production-grade models that power our recommendation and fraud detection systems.

Responsibilities:
- Design and implement machine learning models (classification, regression, NLP)
- Lead end-to-end ML pipelines from data ingestion to model deployment
- Collaborate with product and engineering teams
- Mentor junior data scientists

Must-Have Requirements:
- 5+ years of experience in Data Science or ML Engineering
- Strong proficiency in Python and Scikit-learn
- Experience with Deep Learning frameworks: TensorFlow or PyTorch
- Hands-on experience with NLP and feature engineering
- SQL proficiency and experience with large datasets

Nice to Have:
- Experience with MLOps tools (MLflow, Kubeflow)
- Knowledge of Spark or distributed computing
- Publications or open-source contributions

Education:
- B.Tech / M.Tech / M.S. in Computer Science, Statistics, or related field
""".strip()
    },
    {
        "title": "Full Stack Developer",
        "filename": "jd_full_stack_developer.txt",
        "content": """
Job Title: Full Stack Developer
Company: StartupHub Technologies
Location: Pune, India (On-site)

About the Role:
Join our fast-growing product team building next-generation SaaS applications
using modern web technologies.

Responsibilities:
- Build responsive frontend UIs using React and TypeScript
- Design and maintain RESTful APIs with Node.js and Express
- Manage cloud infrastructure on AWS
- Participate in code reviews and architectural decisions

Must-Have Requirements:
- 3+ years of experience in full-stack development
- Proficiency in JavaScript/TypeScript, React, and Node.js
- Experience with PostgreSQL or MongoDB
- Familiarity with Docker and Git
- Understanding of REST APIs and GraphQL

Nice to Have:
- Experience with Next.js and Tailwind CSS
- Knowledge of Kubernetes and CI/CD pipelines
- Open source contributions

Education:
- B.Tech / B.E. in Computer Science or related field
""".strip()
    },
    {
        "title": "DevOps Engineer",
        "filename": "jd_devops_engineer.txt",
        "content": """
Job Title: DevOps / Platform Engineer
Company: CloudFirst Solutions
Location: Hyderabad, India (Remote)

About the Role:
We need an experienced DevOps Engineer to automate our infrastructure,
streamline CI/CD pipelines, and ensure high availability of our services.

Responsibilities:
- Design and maintain Kubernetes clusters and Helm charts
- Build and optimize CI/CD pipelines using Jenkins and ArgoCD
- Implement infrastructure as code using Terraform
- Monitor systems with Prometheus and Grafana

Must-Have Requirements:
- 4+ years in DevOps / SRE / Platform Engineering
- Strong expertise in Docker and Kubernetes
- Hands-on with AWS or GCP
- Proficiency in Bash scripting and Python
- Experience with Terraform or Ansible

Nice to Have:
- GitOps experience with ArgoCD or Flux
- Knowledge of service meshes (Istio)
- Security tooling experience

Education:
- B.Tech / B.E. in Computer Science, IT, or equivalent
""".strip()
    },
    {
        "title": "Mobile App Developer",
        "filename": "jd_mobile_developer.txt",
        "content": """
Job Title: Senior Mobile App Developer (Flutter)
Company: Fintech Innovations Ltd
Location: Mumbai, India (Hybrid)

About the Role:
Build world-class mobile applications for our banking and payments platform,
serving millions of users across Android and iOS.

Responsibilities:
- Develop cross-platform mobile apps using Flutter and Dart
- Integrate REST APIs and Firebase services
- Ensure app performance and security best practices
- Collaborate with UX designers and backend teams

Must-Have Requirements:
- 3+ years of mobile development experience
- Strong proficiency in Flutter / Dart
- Experience publishing apps on Play Store and App Store
- Knowledge of SQLite and local storage
- Familiarity with REST APIs and Firebase

Nice to Have:
- Experience with React Native or native Android/iOS
- Knowledge of mobile security (certificate pinning, biometrics)

Education:
- B.Tech in CS/IT or equivalent
""".strip()
    },
    {
        "title": "Data Engineer",
        "filename": "jd_data_engineer.txt",
        "content": """
Job Title: Senior Data Engineer
Company: DataFlow Analytics
Location: Bangalore, India (Remote-first)

About the Role:
Design and build robust data pipelines that power our analytics and ML platform.
You'll work with petabyte-scale data across cloud data warehouses.

Responsibilities:
- Build and maintain ETL/ELT pipelines using Apache Spark and Airflow
- Design data models for Snowflake and BigQuery
- Collaborate with data scientists to productionize ML models
- Implement data quality checks and monitoring

Must-Have Requirements:
- 4+ years in Data Engineering
- Strong expertise in Apache Spark and SQL
- Experience with Airflow or similar orchestration tools
- Proficiency with cloud data warehouses (Snowflake, BigQuery, or Redshift)
- Python proficiency for pipeline development

Nice to Have:
- Experience with dbt and Delta Lake
- Knowledge of streaming systems (Kafka, Flink)
- Familiarity with MLOps

Education:
- B.Tech in CS, IT, or Mathematics
""".strip()
    },
    {
        "title": "Product Manager",
        "filename": "jd_product_manager.txt",
        "content": """
Job Title: Product Manager — Growth
Company: EdTech Scale-up
Location: Delhi NCR, India

About the Role:
Lead the growth and monetization product strategy for our EdTech platform
with 5M+ learners. Own the full product lifecycle from ideation to launch.

Responsibilities:
- Define product roadmap and OKRs aligned with business goals
- Write detailed PRDs and user stories
- Drive A/B testing and data-driven feature decisions
- Work cross-functionally with engineering, design, and marketing

Must-Have Requirements:
- 4+ years of product management experience
- Strong analytical skills with SQL proficiency
- Experience with Agile/Scrum methodologies
- Demonstrated ability to use JIRA and Figma
- Experience with user research and stakeholder management

Nice to Have:
- Background in EdTech or consumer internet products
- MBA or equivalent business degree

Education:
- B.Tech / MBA or equivalent
""".strip()
    },
    {
        "title": "Cybersecurity Engineer",
        "filename": "jd_cybersecurity_engineer.txt",
        "content": """
Job Title: Security Engineer (AppSec + CloudSec)
Company: SecureNet Technologies
Location: Bangalore, India (On-site)

About the Role:
Join our security team to protect cloud infrastructure and applications
handling sensitive financial data for 10M+ users.

Responsibilities:
- Conduct penetration testing and vulnerability assessments
- Implement SIEM solutions and incident response procedures
- Perform security code reviews and threat modeling
- Ensure compliance with ISO 27001 and SOC 2

Must-Have Requirements:
- 3+ years in cybersecurity or information security
- Proficiency in penetration testing (Metasploit, Burp Suite)
- Strong knowledge of OWASP Top 10
- Experience with network security and firewalls
- Scripting in Python or Bash

Nice to Have:
- CEH, CISSP, or CompTIA Security+ certification
- Cloud security experience (AWS Security Hub, GCP Security Command Center)
- Knowledge of cryptography

Education:
- B.Tech in CS/IT or relevant security certifications
""".strip()
    },
]

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("🚀 Generating sample data for RAG Profile Matching System\n")

    # Generate resumes
    print(f"📄 Generating 35 resumes in {RESUMES_DIR} ...")
    meta_list = []
    for i in range(35):
        m = generate_resume(i + 1)
        meta_list.append(m)
        print(f"   [{i+1:02d}/35] {m['name']} — {m['domain']} ({m['experience_years']} yrs)")

    # Save metadata index
    with open(RESUMES_DIR / "metadata_index.json", "w") as f:
        json.dump(meta_list, f, indent=2)
    print(f"\n✅ {len(meta_list)} resumes created.")

    # Generate job descriptions
    print(f"\n📋 Generating {len(JOB_DESCRIPTIONS)} job descriptions in {JD_DIR} ...")
    for jd in JOB_DESCRIPTIONS:
        path = JD_DIR / jd["filename"]
        path.write_text(jd["content"])
        print(f"   ✓ {jd['title']}")

    print("\n✅ All sample data generated successfully!")
    print(f"   Resumes:          {RESUMES_DIR}")
    print(f"   Job Descriptions: {JD_DIR}")

if __name__ == "__main__":
    main()
