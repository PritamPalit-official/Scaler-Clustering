<div align="center">

# 🎓 Scaler — Clustering Analysis

### Learner Profiling & Salary Benchmarking Using Manual + Unsupervised Clustering

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Clustering](https://img.shields.io/badge/Hierarchical-Clustering-228B22?style=for-the-badge)](https://scikit-learn.org)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

*Profiling Scaler learners through manual clustering (Designation, Class, Tier flags) and unsupervised learning (K-Means, Hierarchical) to benchmark salaries across companies, positions, and experience levels.*

---

</div>

## 📑 Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset Description](#-dataset-description)
- [Manual Clustering](#-manual-clustering)
- [Unsupervised Clustering](#-unsupervised-clustering)
- [Key Findings](#-key-findings)
- [Insights & Recommendations](#-insights--recommendations)
- [Tools & Technologies](#-tools--technologies)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Author](#-author)

---

## 🎯 Problem Statement

**Scaler** is an online tech-versity offering intensive CS & Data Science courses. The analytics team needs to **profile the best companies and job positions** for learners.

**Objective:** Cluster learners based on their job profile, company, and CTC to:
- Identify top-earning profiles and companies
- Benchmark salaries by position, experience, and company
- Provide actionable career guidance to learners

---

## 📊 Dataset Description

| Metric | Value |
|--------|-------|
| **Total Records** | 205,843 |
| **Unique Learners** | 153,443 |
| **Features** | 7 |
| **CTC Range** | ₹2 — ₹100 Cr (heavy right skew) |
| **Period** | Multiple CTC updates |

### Columns

| Column | Description |
|--------|------------|
| `company_hash` | Anonymized company identifier |
| `email_hash` | Anonymized learner identifier |
| `orgyear` | Employment start year |
| `ctc` | Current CTC (INR) |
| `job_position` | Job role (Backend, FullStack, Data Science, etc.) |
| `ctc_updated_year` | Year of CTC update |

### Top Job Positions
Backend Engineer, FullStack Engineer, Frontend Engineer, Engineering Leadership, QA Engineer, Data Scientist, Android Engineer, SDET, DevOps Engineer

---

## 🏷️ Manual Clustering

### Three-Level Hierarchical Flagging

| Flag | Level | Logic |
|------|-------|-------|
| **Designation** (1/2/3) | Company + Job + YoE | CTC vs avg for same company, position, experience |
| **Class** (1/2/3) | Company + Job | CTC vs avg for same company and position |
| **Tier** (1/2/3) | Company | CTC vs avg for same company |

- **Flag 1:** Earning MORE than peers (top performers)
- **Flag 2:** Earning at AVERAGE level
- **Flag 3:** Earning LESS than peers (below average)

### Manual Clustering Queries
- Top 10 employees overall (Tier 1)
- Top/Bottom 10 Data Science employees (Class 1/3)
- Top 10 companies by CTC
- Top 2 positions per company by CTC
- Experience-based analysis (5/6/7 years)

---

## 🤖 Unsupervised Clustering

### K-Means Clustering
- **Hopkins Statistic** — clustering tendency validation
- **Elbow Method** — optimal K selection
- **Silhouette Analysis** — cluster quality
- **PCA Visualization** — 2D cluster projection

### Hierarchical Clustering
- **Dendrogram** — visual linkage structure
- **Agglomerative Clustering** — bottom-up approach
- Comparison with K-Means results

---

## 🔑 Key Findings

| Finding | Detail |
|---------|--------|
| **CTC Distribution** | Heavy right skew — median ₹9.5L, mean ₹22.7L |
| **Top Positions** | Engineering Leadership, Data Scientists command premium |
| **Experience Impact** | Strong positive correlation with CTC |
| **Company Variance** | Significant CTC differences across companies |
| **Manual Clusters** | 3-tier system effectively segments earners |

---

## 💡 Insights & Recommendations

### For Scaler Learners
| # | Recommendation |
|---|---------------|
| 1 | Target Tier-1 companies for maximum CTC growth |
| 2 | Backend/FullStack engineering roles are most abundant |
| 3 | Data Science & Engineering Leadership command premium CTCs |
| 4 | 5-7 years experience is the sweet spot for salary jumps |

### For Scaler Business
| # | Recommendation |
|---|---------------|
| 1 | Create targeted programs for high-demand positions |
| 2 | Partner with Tier-1 companies for placement |
| 3 | Use cluster profiles for personalized career counseling |
| 4 | Track learner CTC progression post-course completion |

---

## 🛠️ Tools & Technologies

| Category | Tools |
|----------|-------|
| **Language** | Python 3.11 |
| **Data Analysis** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Clustering** | K-Means, Agglomerative, Hopkins |
| **Preprocessing** | Regex, StandardScaler, LabelEncoder |
| **Dimensionality** | PCA |
| **Notebook** | Jupyter Notebook |

---

## 📁 Project Structure

```
Scaler-Clustering/
│
├── 📓 Scaler_Clustering.ipynb           # Main analysis notebook
├── 📄 Scaler_Clustering.py              # Python script version
├── 📋 requirements.txt                  # Dependencies
├── 📝 README.md                         # This file
├── 🚫 .gitignore
│
├── 📂 data/
│   ├── scaler_data.csv                  # Main dataset (205K records)
│   └── scaler_job_positions_mapping.csv # Job position mapping
│
└── 📂 images/                           # Saved visualizations
```

---

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/PritamPalit-official/Scaler-Clustering.git
cd Scaler-Clustering

# Install dependencies
pip install -r requirements.txt

# Run the notebook
jupyter notebook Scaler_Clustering.ipynb
```

---

## 🛠️ Development & Testing

To maintain production-ready code quality, this repository includes dev dependencies, unit testing configurations, and automated CI pipelines:

### 📦 Setup Developer Dependencies
Install the required development and testing packages:
```bash
pip install -r requirements-dev.txt
```

### 🧪 Run Unit Tests Locally
Run the test suite using Python's built-in `unittest` runner:
```bash
python -m unittest discover -s tests -p "test_*.py"
```

### ⚙️ Continuous Integration (CI)
A GitHub Actions workflow is configured in `.github/workflows/ci.yml`. On every `push` and `pull_request` to the repository, it automatically:
1. Provisions an Ubuntu runner with Python 3.10.
2. Installs dependencies from both `requirements.txt` and `requirements-dev.txt`.
3. Runs the test suite to verify code integrity and prevent regressions.

---

## 👤 Author

<div align="center">

**Pritam Palit**

*Data Analyst | Clustering & Segmentation | Salary Analytics*

[![GitHub](https://img.shields.io/badge/GitHub-PritamPalit--official-181717?style=for-the-badge&logo=github)](https://github.com/PritamPalit-official)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Pritam_Palit-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/pritam-palit-77b2071b4/)

</div>

---

<div align="center">
⭐ **If you found this project helpful, please give it a star!** ⭐
</div>
