#!/usr/bin/env bash
# =============================================================================
# setup.sh — One-command setup for RAG Profile Matching System
# =============================================================================
set -e

GREEN='\033[0;32m'; CYAN='\033[0;36m'; YELLOW='\033[1;33m'; NC='\033[0m'

echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"
echo -e "${CYAN}   RAG Profile Matching System — Setup Script         ${NC}"
echo -e "${CYAN}══════════════════════════════════════════════════════${NC}\n"

# 1. Python version check
echo -e "${GREEN}[1/5] Checking Python version...${NC}"
python3 --version || { echo "Python 3 required!"; exit 1; }

# 2. Install dependencies
echo -e "${GREEN}[2/5] Installing Python dependencies...${NC}"
pip install --break-system-packages \
    chromadb \
    sentence-transformers \
    pdfplumber \
    reportlab \
    python-docx \
    rank-bm25 \
    nltk \
    numpy \
    pandas \
    tqdm \
    rich \
    tabulate \
    colorama \
    matplotlib \
    seaborn \
    jupyter \
    ipykernel \
    -q

echo -e "${GREEN}[3/5] Creating project directories...${NC}"
mkdir -p resumes job_descriptions vector_db outputs notebooks

# 4. Download spaCy model (optional, used for advanced NLP)
echo -e "${GREEN}[4/5] Downloading NLP model (optional)...${NC}"
python3 -m spacy download en_core_web_sm -q 2>/dev/null || \
    echo -e "${YELLOW}  ⚠ spaCy model skipped — not required for core functionality${NC}"

# 5. Generate sample data
echo -e "${GREEN}[5/5] Generating 35 sample resumes and 7 job descriptions...${NC}"
python3 generate_sample_data.py

echo ""
echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}✅ Setup complete! Next steps:${NC}"
echo ""
echo -e "  ${YELLOW}1. Index all resumes into ChromaDB:${NC}"
echo -e "     python3 resume_rag.py"
echo ""
echo -e "  ${YELLOW}2. Run job matching demo:${NC}"
echo -e "     python3 job_matcher.py --demo --save"
echo ""
echo -e "  ${YELLOW}3. Match a specific JD:${NC}"
echo -e "     python3 job_matcher.py --jd job_descriptions/jd_senior_data_scientist.txt --save"
echo ""
echo -e "  ${YELLOW}4. Interactive mode:${NC}"
echo -e "     python3 job_matcher.py"
echo ""
echo -e "  ${YELLOW}5. Launch Jupyter notebook:${NC}"
echo -e "     jupyter notebook notebooks/analysis.ipynb"
echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"
