# %% [markdown]
# # 🎓 Scaler Clustering Case Study
# **Profiling Best Companies & Job Positions for Scaler Learners Using Clustering**
#
# **Author:** Pritam Palit
#
# ---
#
# ## Table of Contents
# 1. [Problem Statement & EDA](#1-problem-statement--eda)
# 2. [Data Preprocessing](#2-data-preprocessing)
# 3. [Manual Clustering](#3-manual-clustering)
# 4. [Unsupervised Learning](#4-unsupervised-learning)
# 5. [Actionable Insights & Recommendations](#5-actionable-insights--recommendations)

# %% [markdown]
# ---
# ## 1. Problem Statement & EDA
#
# ### Problem Statement
# **Scaler** is an online tech-versity offering intensive technology courses. The objective of this
# case study is to **profile and cluster** the best companies and job positions for Scaler learners
# based on their compensation (CTC), job roles, experience, and company data.
#
# **Goals:**
# - Understand the CTC distribution and factors influencing it
# - Identify top-paying companies and job positions
# - Perform manual clustering to classify employees as above/below average earners
# - Apply unsupervised learning (K-Means, Hierarchical) to discover natural groupings
# - Provide actionable recommendations for Scaler learners and the business

# %%
# Import all required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
import warnings

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('viridis')
pd.set_option('display.max_columns', 20)
pd.set_option('display.max_rows', 100)
pd.set_option('display.float_format', lambda x: f'{x:.2f}')

# Create images directory
IMG_DIR = 'images'
os.makedirs(IMG_DIR, exist_ok=True)

print("✅ All libraries imported successfully!")

# %% [markdown]
# ### 1.1 Load Data

# %%
# Load main dataset
df = pd.read_csv(os.path.join('data', 'scaler_data.csv'))
print(f"Main dataset shape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")
df.head()

# %%
# Load job positions mapping
job_mapping = pd.read_csv(os.path.join('data', 'scaler_job_positions_mapping.csv'))
print(f"Job mapping shape: {job_mapping.shape}")
print(f"\nColumns: {job_mapping.columns.tolist()}")
job_mapping.head(10)

# %%
# Drop the unnecessary index column
df.drop(columns=['Unnamed: 0'], inplace=True)
print(f"Shape after dropping index column: {df.shape}")
df.head()

# %% [markdown]
# ### 1.2 Basic Data Inspection

# %%
# Data types
print("=" * 60)
print("DATA TYPES")
print("=" * 60)
df.dtypes

# %%
# Statistical summary
print("=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)
df.describe()

# %%
# Detailed info
print("=" * 60)
print("DATASET INFO")
print("=" * 60)
df.info()

# %%
# Missing values analysis
print("=" * 60)
print("MISSING VALUES")
print("=" * 60)
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing %', ascending=False)
print(missing_df)
print(f"\nTotal rows: {len(df)}")

# %%
# Check for duplicates
print("=" * 60)
print("DUPLICATE ANALYSIS")
print("=" * 60)
print(f"Total rows: {len(df)}")
print(f"Exact duplicate rows: {df.duplicated().sum()}")
print(f"Unique email_hash (learners): {df['email_hash'].nunique()}")
print(f"Average rows per learner: {len(df) / df['email_hash'].nunique():.2f}")

# %%
# Frequency of entries per learner
entries_per_learner = df.groupby('email_hash').size().reset_index(name='entry_count')
print("Entry count distribution per learner:")
print(entries_per_learner['entry_count'].describe())
print(f"\nLearners with multiple entries: {(entries_per_learner['entry_count'] > 1).sum()}")
print(f"Learners with single entry: {(entries_per_learner['entry_count'] == 1).sum()}")

# %%
# Top learners by number of entries
print("\nTop 10 learners by number of entries:")
print(entries_per_learner.nlargest(10, 'entry_count'))

# %% [markdown]
# **Inference:** The dataset has 205,843 rows but only ~153,443 unique learners, meaning many learners
# have multiple CTC entries across different years. The key missing values are in `job_position`
# (~52,564 missing, ~25.5%), with minor missingness in `company_hash` (44) and `orgyear` (86).

# %% [markdown]
# ### 1.3 Univariate Analysis

# %%
# CTC Distribution
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

axes[0].hist(df['ctc'].dropna(), bins=100, edgecolor='black', alpha=0.7, color='steelblue')
axes[0].set_title('CTC Distribution (Raw Scale)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('CTC (INR)')
axes[0].set_ylabel('Frequency')

axes[1].hist(np.log1p(df['ctc'].dropna()), bins=100, edgecolor='black', alpha=0.7, color='darkorange')
axes[1].set_title('CTC Distribution (Log Scale)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Log(CTC + 1)')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '01_ctc_distribution.png'), dpi=150, bbox_inches='tight')
plt.show()
print(f"CTC Statistics:\n  Mean: {df['ctc'].mean():,.0f}\n  Median: {df['ctc'].median():,.0f}\n  Max: {df['ctc'].max():,.0f}\n  Min: {df['ctc'].min():,.0f}")

# %% [markdown]
# **Inference:** The CTC distribution is heavily right-skewed with extreme outliers (max ~1 billion INR).
# The log-transformed distribution appears more normal, with most learners earning between 5-20 LPA.
# The mean (22.7L) is significantly higher than the median (9.5L), confirming the positive skew.

# %%
# Organization Year distribution
fig, ax = plt.subplots(figsize=(12, 5))
orgyear_valid = df['orgyear'].dropna()
orgyear_reasonable = orgyear_valid[(orgyear_valid >= 1980) & (orgyear_valid <= 2025)]
ax.hist(orgyear_reasonable, bins=50, edgecolor='black', alpha=0.7, color='mediumseagreen')
ax.set_title('Distribution of Organization Start Year (orgyear)', fontsize=14, fontweight='bold')
ax.set_xlabel('Year')
ax.set_ylabel('Frequency')
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '02_orgyear_distribution.png'), dpi=150, bbox_inches='tight')
plt.show()

# Check erroneous values
print("\nErroneous orgyear values:")
print(f"  orgyear == 0: {(df['orgyear'] == 0).sum()}")
print(f"  orgyear > 2025: {(df['orgyear'] > 2025).sum()}")
print(f"  orgyear < 1970: {(df['orgyear'] < 1970).sum()}")
print(f"\nSample erroneous values:")
print(df[df['orgyear'] > 2025]['orgyear'].unique()[:10])
print(df[df['orgyear'] < 1970]['orgyear'].dropna().unique()[:10])

# %% [markdown]
# **Inference:** Most learners started their careers between 2010-2022. There are erroneous values
# like orgyear=0 and orgyear=20165 that need to be cleaned. These are likely data entry errors.

# %%
# CTC Updated Year distribution
fig, ax = plt.subplots(figsize=(10, 5))
df['ctc_updated_year'].dropna().value_counts().sort_index().plot(kind='bar', ax=ax,
    color='coral', edgecolor='black', alpha=0.8)
ax.set_title('Distribution of CTC Updated Year', fontsize=14, fontweight='bold')
ax.set_xlabel('Year')
ax.set_ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '03_ctc_updated_year.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# **Inference:** CTC updates are concentrated in 2019-2021, indicating that most learners
# reported their salary during this period. This gives us a snapshot of compensation trends
# during these years.

# %%
# Job Position distribution
fig, ax = plt.subplots(figsize=(14, 6))
job_counts = df['job_position'].value_counts().head(15)
sns.barplot(x=job_counts.values, y=job_counts.index, ax=ax, palette='viridis')
ax.set_title('Top 15 Job Positions (Count)', fontsize=14, fontweight='bold')
ax.set_xlabel('Count')
ax.set_ylabel('Job Position')
for i, v in enumerate(job_counts.values):
    ax.text(v + 100, i, f'{v:,}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '04_job_position_distribution.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# **Inference:** The most common job positions are Backend Engineer, FullStack Engineer, and Other.
# Frontend Engineer, Data Scientist, and various management roles also appear frequently.
# The "Other" category is significant, and the ~52K missing values need attention.

# %% [markdown]
# ### 1.4 Bivariate Analysis

# %%
# CTC by Job Position (Top 10 positions)
fig, ax = plt.subplots(figsize=(14, 7))
top_jobs = df['job_position'].value_counts().head(10).index
df_top_jobs = df[df['job_position'].isin(top_jobs)]

sns.boxplot(data=df_top_jobs, x='ctc', y='job_position', order=top_jobs, ax=ax,
            palette='Set2', showfliers=False)
ax.set_title('CTC Distribution by Job Position (Top 10, Outliers Hidden)', fontsize=14, fontweight='bold')
ax.set_xlabel('CTC (INR)')
ax.set_ylabel('Job Position')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/100000:.0f}L'))
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '05_ctc_by_job_position.png'), dpi=150, bbox_inches='tight')
plt.show()

# %%
# Median CTC by Job Position
median_ctc_by_job = df.groupby('job_position')['ctc'].median().sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(12, 6))
median_ctc_by_job.plot(kind='barh', ax=ax, color='steelblue', edgecolor='black', alpha=0.8)
ax.set_title('Top 15 Job Positions by Median CTC', fontsize=14, fontweight='bold')
ax.set_xlabel('Median CTC (INR)')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/100000:.0f}L'))
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '06_median_ctc_by_job.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# **Inference:** There is significant variation in CTC across job positions. Backend and FullStack
# Engineers show wide CTC ranges. Some specialized roles command higher median CTCs.

# %%
# Top 15 companies by median CTC (with at least 50 entries)
company_stats = df.groupby('company_hash').agg(
    median_ctc=('ctc', 'median'),
    count=('ctc', 'count')
).reset_index()
company_stats_filtered = company_stats[company_stats['count'] >= 50].nlargest(15, 'median_ctc')

fig, ax = plt.subplots(figsize=(14, 6))
sns.barplot(data=company_stats_filtered, x='median_ctc', y='company_hash', ax=ax,
            palette='magma')
ax.set_title('Top 15 Companies by Median CTC (min 50 entries)', fontsize=14, fontweight='bold')
ax.set_xlabel('Median CTC (INR)')
ax.set_ylabel('Company')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/100000:.0f}L'))
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '07_top_companies_by_ctc.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# **Inference:** There is a clear hierarchy among companies in terms of compensation.
# Top companies offer significantly higher median CTCs compared to the average, highlighting
# the importance of company selection for career growth.

# %%
# Correlation analysis
fig, ax = plt.subplots(figsize=(8, 6))
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, fmt='.3f',
            square=True, ax=ax, linewidths=0.5)
ax.set_title('Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '08_correlation_matrix.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# **Inference:** The numerical features show low linear correlations with CTC.
# This suggests that CTC is influenced by a combination of factors (company, role, experience)
# rather than a single predictor. Clustering can help uncover these multi-dimensional patterns.

# %% [markdown]
# ---
# ## 2. Data Preprocessing

# %% [markdown]
# ### 2.1 Clean Special Characters Using Regex

# %%
# Define cleaning function
def clean_string(text):
    """Remove special characters (tabs, special chars) from strings, keeping only alphanumeric and spaces."""
    if pd.isna(text):
        return text
    return re.sub(r'[^A-Za-z0-9 ]+', '', str(text)).strip()

# Clean company_hash
print("Before cleaning company_hash:")
print(df['company_hash'].head())
df['company_hash'] = df['company_hash'].apply(clean_string)
print("\nAfter cleaning company_hash:")
print(df['company_hash'].head())

# %%
# Clean job_position
print("Before cleaning job_position:")
print(df['job_position'].dropna().head())
df['job_position'] = df['job_position'].apply(clean_string)
print("\nAfter cleaning job_position:")
print(df['job_position'].dropna().head())
print(f"\nUnique job positions after cleaning: {df['job_position'].nunique()}")

# %% [markdown]
# **Inference:** Special characters like `\t` have been removed from company names and job positions
# using regex. This ensures consistency in grouping and analysis.

# %% [markdown]
# ### 2.2 Missing Value Treatment

# %%
# Handle missing company_hash (44 missing) - fill with 'Unknown'
print(f"Missing company_hash before: {df['company_hash'].isnull().sum()}")
df['company_hash'].fillna('Unknown', inplace=True)
print(f"Missing company_hash after: {df['company_hash'].isnull().sum()}")

# %%
# Handle missing orgyear (86 missing) - median imputation
print(f"\nMissing orgyear before: {df['orgyear'].isnull().sum()}")
orgyear_median = df['orgyear'][(df['orgyear'] >= 1990) & (df['orgyear'] <= 2025)].median()
print(f"Median orgyear (valid range): {orgyear_median}")
df['orgyear'].fillna(orgyear_median, inplace=True)
print(f"Missing orgyear after: {df['orgyear'].isnull().sum()}")

# %%
# Fix erroneous orgyear values
print("\nErroneous orgyear values before fixing:")
print(f"  orgyear == 0: {(df['orgyear'] == 0).sum()}")
print(f"  orgyear > 2025: {(df['orgyear'] > 2025).sum()}")
print(f"  orgyear < 1980: {(df['orgyear'] < 1980).sum()}")

# Clip orgyear to reasonable range [1990, 2025]
df['orgyear'] = df['orgyear'].clip(lower=1990, upper=2025)

print("\nAfter clipping to [1990, 2025]:")
print(f"  orgyear min: {df['orgyear'].min()}")
print(f"  orgyear max: {df['orgyear'].max()}")

# %%
# Handle missing job_position using mapping file
print(f"\nMissing job_position before: {df['job_position'].isnull().sum()}")

# Clean the mapping file too
job_mapping['Original'] = job_mapping['Original'].apply(lambda x: clean_string(str(x)).lower().strip())
job_mapping['New'] = job_mapping['New'].apply(lambda x: clean_string(str(x)).strip())

# Create mapping dictionary
mapping_dict = dict(zip(job_mapping['Original'], job_mapping['New']))

# Apply mapping: for missing job_positions, try to find a mapping, else fill with 'Other'
# Also standardize existing job positions using the mapping
def map_job_position(val):
    if pd.isna(val) or val == '':
        return 'Other'
    val_lower = val.lower().strip()
    if val_lower in mapping_dict:
        return mapping_dict[val_lower]
    return val

df['job_position'] = df['job_position'].apply(map_job_position)
# Fill any remaining nulls
df['job_position'].fillna('Other', inplace=True)

print(f"Missing job_position after: {df['job_position'].isnull().sum()}")
print(f"\nTop 10 job positions after mapping:")
print(df['job_position'].value_counts().head(10))

# %% [markdown]
# **Inference:** Missing values have been handled:
# - `company_hash`: 44 missing → filled with 'Unknown'
# - `orgyear`: 86 missing → filled with median; erroneous values clipped to [1990, 2025]
# - `job_position`: ~52,564 missing → mapped using the job positions mapping file, remaining filled with 'Other'

# %% [markdown]
# ### 2.3 Remove Duplicates

# %%
# Check and drop exact duplicates
print(f"Shape before removing duplicates: {df.shape}")
print(f"Exact duplicates: {df.duplicated().sum()}")
df.drop_duplicates(inplace=True)
print(f"Shape after removing exact duplicates: {df.shape}")

# %%
# For same email_hash, keep only the latest entry (by ctc_updated_year)
print(f"\nShape before keeping latest per learner: {df.shape}")
print(f"Unique learners: {df['email_hash'].nunique()}")

# Fill ctc_updated_year NaN before sorting (use 0 so NaN entries are de-prioritized)
df['ctc_updated_year'] = df['ctc_updated_year'].fillna(0)

# Sort by ctc_updated_year descending and keep first (latest) entry per email_hash
df.sort_values('ctc_updated_year', ascending=False, inplace=True)
df.drop_duplicates(subset=['email_hash'], keep='first', inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"Shape after keeping latest per learner: {df.shape}")
print(f"Unique learners: {df['email_hash'].nunique()}")

# %% [markdown]
# **Inference:** After removing exact duplicates and keeping only the latest CTC entry per learner,
# we have a clean dataset with one row per unique learner.

# %% [markdown]
# ### 2.4 Feature Engineering

# %%
# Create years_of_experience
current_year = 2024
df['years_of_experience'] = current_year - df['orgyear']

# Clip to reasonable range [0, 40]
df['years_of_experience'] = df['years_of_experience'].clip(lower=0, upper=40)

# Fill any remaining NaN in years_of_experience
df['years_of_experience'] = df['years_of_experience'].fillna(df['years_of_experience'].median())

print("Years of Experience statistics:")
print(df['years_of_experience'].describe())

# %%
# Create experience bands
bins = [0, 2, 5, 10, 15, 20, 40]
labels = ['0-2 yrs', '3-5 yrs', '6-10 yrs', '11-15 yrs', '16-20 yrs', '20+ yrs']
df['experience_band'] = pd.cut(df['years_of_experience'], bins=bins, labels=labels, include_lowest=True)

print("\nExperience Band distribution:")
print(df['experience_band'].value_counts().sort_index())

# %%
# Visualize new features
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

axes[0].hist(df['years_of_experience'], bins=40, edgecolor='black', alpha=0.7, color='steelblue')
axes[0].set_title('Years of Experience Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Years of Experience')
axes[0].set_ylabel('Frequency')

df['experience_band'].value_counts().sort_index().plot(kind='bar', ax=axes[1],
    color='coral', edgecolor='black', alpha=0.8)
axes[1].set_title('Experience Band Distribution', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Experience Band')
axes[1].set_ylabel('Count')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '09_experience_distribution.png'), dpi=150, bbox_inches='tight')
plt.show()

# %%
# Final cleaned dataset overview
print("=" * 60)
print("CLEANED DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nData types:\n{df.dtypes}")
df.head()

# %% [markdown]
# ---
# ## 3. Manual Clustering
#
# In this section, we perform manual clustering by grouping data at various levels
# (Company + Job + Experience, Company + Job, Company) and flagging learners based on
# whether they earn above, at, or below the average for their group.

# %% [markdown]
# ### 3.1 Five Point Summary

# %%
# Round years_of_experience for grouping
# fillna to handle any remaining NaN before int conversion
df['years_of_experience'] = df['years_of_experience'].fillna(0)
df['yoe_rounded'] = df['years_of_experience'].round().astype(int)

# Five-point summary at Company + Job Position + Years of Experience level
summary_cjy = df.groupby(['company_hash', 'job_position', 'yoe_rounded']).agg(
    avg_ctc_cjy=('ctc', 'mean'),
    median_ctc_cjy=('ctc', 'median'),
    min_ctc_cjy=('ctc', 'min'),
    max_ctc_cjy=('ctc', 'max'),
    count_cjy=('ctc', 'count')
).reset_index()

print("Five-Point Summary: Company + Job Position + Years of Experience")
print(f"Shape: {summary_cjy.shape}")
summary_cjy.head(10)

# %%
# Five-point summary at Company + Job Position level
summary_cj = df.groupby(['company_hash', 'job_position']).agg(
    avg_ctc_cj=('ctc', 'mean'),
    median_ctc_cj=('ctc', 'median'),
    min_ctc_cj=('ctc', 'min'),
    max_ctc_cj=('ctc', 'max'),
    count_cj=('ctc', 'count')
).reset_index()

print("\nFive-Point Summary: Company + Job Position")
print(f"Shape: {summary_cj.shape}")
summary_cj.head(10)

# %%
# Five-point summary at Company level
summary_c = df.groupby('company_hash').agg(
    avg_ctc_c=('ctc', 'mean'),
    median_ctc_c=('ctc', 'median'),
    min_ctc_c=('ctc', 'min'),
    max_ctc_c=('ctc', 'max'),
    count_c=('ctc', 'count')
).reset_index()

print("\nFive-Point Summary: Company Level")
print(f"Shape: {summary_c.shape}")
summary_c.head(10)

# %% [markdown]
# ### 3.2 Designation Flag (Company + Job Position + Years of Experience Level)

# %%
# Merge five-point summary back to original dataframe
df = df.merge(summary_cjy, on=['company_hash', 'job_position', 'yoe_rounded'], how='left')

# Create Designation flag
# 1 = Above average, 2 = Average, 3 = Below average
def assign_designation(row):
    if row['ctc'] > row['avg_ctc_cjy']:
        return 1  # Above average
    elif row['ctc'] == row['avg_ctc_cjy']:
        return 2  # Average
    else:
        return 3  # Below average

df['designation'] = df.apply(assign_designation, axis=1)

print("Designation Flag Distribution:")
print(df['designation'].value_counts().sort_index())
print("\nDesignation Mapping:")
print("  1 = Above Average (earning more than peers with same company, job, experience)")
print("  2 = Average (earning same as peers)")
print("  3 = Below Average (earning less than peers)")

# %% [markdown]
# **Inference:** The Designation flag classifies each learner at the most granular level —
# comparing their CTC against the average for the same company, job position, AND years of experience.
# Designation 2 (average) is common because many groups have a single member where CTC equals the mean.

# %% [markdown]
# ### 3.3 Class Flag (Company + Job Position Level)

# %%
# Merge Company + Job Position summary
df = df.merge(summary_cj, on=['company_hash', 'job_position'], how='left')

# Create Class flag
def assign_class(row):
    if row['ctc'] > row['avg_ctc_cj']:
        return 1  # Earning more than peers
    elif row['ctc'] == row['avg_ctc_cj']:
        return 2  # Average
    else:
        return 3  # Below peers

df['class_flag'] = df.apply(assign_class, axis=1)

print("Class Flag Distribution:")
print(df['class_flag'].value_counts().sort_index())
print("\nClass Mapping:")
print("  1 = Earning MORE than peers (same company & job position)")
print("  2 = Earning SAME as peers")
print("  3 = Earning LESS than peers")

# %% [markdown]
# ### 3.4 Tier Flag (Company Level)

# %%
# Merge Company-level summary
df = df.merge(summary_c, on='company_hash', how='left')

# Create Tier flag
def assign_tier(row):
    if row['ctc'] > row['avg_ctc_c']:
        return 1  # Top earner
    elif row['ctc'] == row['avg_ctc_c']:
        return 2  # Average
    else:
        return 3  # Bottom earner

df['tier'] = df.apply(assign_tier, axis=1)

print("Tier Flag Distribution:")
print(df['tier'].value_counts().sort_index())
print("\nTier Mapping:")
print("  Tier 1 = Top earner at company (CTC > company avg)")
print("  Tier 2 = Average earner at company (CTC == company avg)")
print("  Tier 3 = Below-average earner at company (CTC < company avg)")

# %%
# Visualize manual clustering flags
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

labels_map = {1: 'Above Avg', 2: 'Average', 3: 'Below Avg'}

for idx, (col, title) in enumerate([
    ('designation', 'Designation\n(Company+Job+YoE)'),
    ('class_flag', 'Class\n(Company+Job)'),
    ('tier', 'Tier\n(Company)')
]):
    counts = df[col].value_counts().sort_index()
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    axes[idx].bar([labels_map[k] for k in counts.index], counts.values,
                  color=colors, edgecolor='black', alpha=0.8)
    axes[idx].set_title(title, fontsize=13, fontweight='bold')
    axes[idx].set_ylabel('Count')
    for i, v in enumerate(counts.values):
        axes[idx].text(i, v + 200, f'{v:,}', ha='center', fontsize=10)

plt.suptitle('Manual Clustering Flag Distributions', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '10_manual_clustering_flags.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 3.5 Manual Clustering Insights

# %%
# Insight 1: Top 10 employees (Tier 1) earning more than most
print("=" * 80)
print("🏆 TOP 10 EMPLOYEES (Tier 1) EARNING MORE THAN MOST AT THEIR COMPANY")
print("=" * 80)
tier1_top = df[df['tier'] == 1].nlargest(10, 'ctc')[
    ['email_hash', 'company_hash', 'job_position', 'ctc', 'years_of_experience', 'tier']
]
print(tier1_top.to_string(index=False))

# %%
# Insight 2: Top 10 Data Science employees (Class 1) earning more than peers
print("=" * 80)
print("🏆 TOP 10 DATA SCIENCE EMPLOYEES (Class 1) EARNING MORE THAN PEERS")
print("=" * 80)
ds_roles = df['job_position'].str.lower().str.contains('data sci|data analy|machine learn|ml engineer|ai ', na=False)
ds_class1 = df[(ds_roles) & (df['class_flag'] == 1)].nlargest(10, 'ctc')[
    ['email_hash', 'company_hash', 'job_position', 'ctc', 'years_of_experience', 'class_flag']
]
if len(ds_class1) > 0:
    print(ds_class1.to_string(index=False))
else:
    # Fallback: try broader search
    ds_roles2 = df['job_position'].str.lower().str.contains('data|scien|analy|ml|machine', na=False)
    ds_class1 = df[(ds_roles2) & (df['class_flag'] == 1)].nlargest(10, 'ctc')[
        ['email_hash', 'company_hash', 'job_position', 'ctc', 'years_of_experience', 'class_flag']
    ]
    print(ds_class1.to_string(index=False))

# %%
# Insight 3: Bottom 10 Data Science employees (Class 3)
print("=" * 80)
print("⚠️ BOTTOM 10 DATA SCIENCE EMPLOYEES (Class 3) EARNING BELOW PEERS")
print("=" * 80)
ds_roles_all = df['job_position'].str.lower().str.contains('data|scien|analy|ml|machine', na=False)
ds_class3 = df[(ds_roles_all) & (df['class_flag'] == 3)].nsmallest(10, 'ctc')[
    ['email_hash', 'company_hash', 'job_position', 'ctc', 'years_of_experience', 'class_flag']
]
print(ds_class3.to_string(index=False))

# %%
# Insight 4: Bottom 10 employees overall (Tier 3)
print("=" * 80)
print("⚠️ BOTTOM 10 EMPLOYEES OVERALL (Tier 3) EARNING BELOW COMPANY AVERAGE")
print("=" * 80)
tier3_bottom = df[df['tier'] == 3].nsmallest(10, 'ctc')[
    ['email_hash', 'company_hash', 'job_position', 'ctc', 'years_of_experience', 'tier']
]
print(tier3_bottom.to_string(index=False))

# %%
# Insight 5: Top 10 employees with 5/6/7 years experience earning more than peers
print("=" * 80)
print("🏆 TOP 10 EMPLOYEES WITH 5-7 YEARS EXPERIENCE (Tier 1)")
print("=" * 80)
exp_567 = df[(df['years_of_experience'].isin([5, 6, 7])) & (df['tier'] == 1)].nlargest(10, 'ctc')[
    ['email_hash', 'company_hash', 'job_position', 'ctc', 'years_of_experience', 'tier']
]
print(exp_567.to_string(index=False))

# %%
# Insight 6: Top 10 companies by CTC
print("=" * 80)
print("🏢 TOP 10 COMPANIES BY MEDIAN CTC")
print("=" * 80)
# Filter companies with at least 10 learners for meaningful comparison
top_companies = summary_c[summary_c['count_c'] >= 10].nlargest(10, 'median_ctc_c')[
    ['company_hash', 'avg_ctc_c', 'median_ctc_c', 'min_ctc_c', 'max_ctc_c', 'count_c']
]
print(top_companies.to_string(index=False))

# %%
# Visualize top companies
fig, ax = plt.subplots(figsize=(14, 6))
top10 = top_companies.copy()
sns.barplot(data=top10, x='median_ctc_c', y='company_hash', ax=ax, palette='viridis')
ax.set_title('Top 10 Companies by Median CTC (min 10 employees)', fontsize=14, fontweight='bold')
ax.set_xlabel('Median CTC (INR)')
ax.set_ylabel('Company')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/100000:.0f}L'))
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '11_top10_companies.png'), dpi=150, bbox_inches='tight')
plt.show()

# %%
# Insight 7: Top 2 positions in every company by CTC (for top 15 companies)
print("=" * 80)
print("📋 TOP 2 JOB POSITIONS IN TOP 15 COMPANIES BY MEDIAN CTC")
print("=" * 80)
top15_companies = summary_c[summary_c['count_c'] >= 10].nlargest(15, 'median_ctc_c')['company_hash'].tolist()

for company in top15_companies:
    company_data = df[df['company_hash'] == company]
    top2_jobs = company_data.groupby('job_position')['ctc'].median().nlargest(2)
    print(f"\n🏢 {company}:")
    for job, ctc in top2_jobs.items():
        print(f"   {job}: ₹{ctc:,.0f}")

# %% [markdown]
# **Summary of Manual Clustering Insights:**
# - Tier 1 employees (earning above company average) represent the top performers at their companies
# - There's significant pay disparity even within the same company-role combination
# - Data Science roles show wide CTC variance, indicating skill/company-based differentiation
# - Mid-experience (5-7 years) professionals at top companies can earn exceptionally high CTCs
# - Top companies consistently offer 2-5x the median CTC compared to average companies

# %% [markdown]
# ---
# ## 4. Unsupervised Learning

# %% [markdown]
# ### 4.1 Data Processing for Clustering

# %%
# Select features for clustering
# We'll use: ctc, years_of_experience, and encoded job_position
# Create a clean clustering dataframe

df_cluster = df[['ctc', 'years_of_experience', 'job_position', 'company_hash']].copy()

# Label encode job_position
le_job = LabelEncoder()
df_cluster['job_position_encoded'] = le_job.fit_transform(df_cluster['job_position'].astype(str))

# For company, encode the top 50 companies; rest as 'Other'
top_50_companies = df_cluster['company_hash'].value_counts().head(50).index
df_cluster['company_cluster'] = df_cluster['company_hash'].apply(
    lambda x: x if x in top_50_companies else 'Other_Company'
)
le_company = LabelEncoder()
df_cluster['company_encoded'] = le_company.fit_transform(df_cluster['company_cluster'])

# Select numerical features for clustering
cluster_features = ['ctc', 'years_of_experience', 'job_position_encoded', 'company_encoded']
X = df_cluster[cluster_features].copy()

# Handle any remaining NaN
X = X.dropna()
print(f"Clustering dataset shape: {X.shape}")
print(X.describe())

# %%
# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"Scaled features shape: {X_scaled.shape}")
print(f"Scaled means (should be ~0): {X_scaled.mean(axis=0).round(4)}")
print(f"Scaled stds (should be ~1): {X_scaled.std(axis=0).round(4)}")

# %% [markdown]
# ### 4.2 Clustering Tendency — Hopkins Statistic

# %%
def hopkins_statistic(X, sample_size=None):
    """
    Calculate the Hopkins Statistic to assess clustering tendency.
    Values close to 1 indicate highly clusterable data.
    Values close to 0.5 indicate random data.
    """
    n = X.shape[0]
    if sample_size is None:
        sample_size = min(int(n * 0.05), 500)

    np.random.seed(42)

    # Random sample from data
    sample_indices = np.random.choice(n, sample_size, replace=False)
    sample = X[sample_indices]

    # Generate random points within data range
    random_points = np.random.uniform(X.min(axis=0), X.max(axis=0), (sample_size, X.shape[1]))

    # Fit nearest neighbors
    nn = NearestNeighbors(n_neighbors=2)
    nn.fit(X)

    # Distances from sample points to nearest neighbor
    u_dist, _ = nn.kneighbors(sample)
    u_dist = u_dist[:, 1]  # distance to 2nd nearest (1st is itself if sample is from X)

    # Distances from random points to nearest neighbor
    w_dist, _ = nn.kneighbors(random_points)
    w_dist = w_dist[:, 0]  # distance to nearest neighbor

    H = w_dist.sum() / (w_dist.sum() + u_dist.sum())
    return H

# Use a sample for efficiency
np.random.seed(42)
sample_idx = np.random.choice(len(X_scaled), min(20000, len(X_scaled)), replace=False)
X_sample = X_scaled[sample_idx]

hopkins = hopkins_statistic(X_sample, sample_size=300)
print(f"Hopkins Statistic: {hopkins:.4f}")
print(f"\nInterpretation:")
if hopkins > 0.75:
    print(f"  H = {hopkins:.4f} >> 0.5 → Data has significant clustering tendency! ✅")
elif hopkins > 0.5:
    print(f"  H = {hopkins:.4f} > 0.5 → Data has some clustering tendency.")
else:
    print(f"  H = {hopkins:.4f} ≈ 0.5 → Data appears random, clustering may not be meaningful.")

# %% [markdown]
# **Inference:** The Hopkins statistic helps us determine if the data has a natural tendency to form
# clusters. A value significantly greater than 0.5 suggests the data is clusterable.

# %% [markdown]
# ### 4.3 K-Means Clustering

# %%
# Use a reasonable sample for efficient clustering
np.random.seed(42)
sample_size_km = min(30000, len(X_scaled))
sample_indices_km = np.random.choice(len(X_scaled), sample_size_km, replace=False)
X_km = X_scaled[sample_indices_km]
print(f"K-Means sample size: {X_km.shape[0]}")

# %%
# Elbow Method
inertias = []
silhouette_scores = []
K_range = range(2, 11)

print("Running Elbow Method and Silhouette Analysis...")
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    km.fit(X_km)
    inertias.append(km.inertia_)
    sil_score = silhouette_score(X_km, km.labels_, sample_size=5000, random_state=42)
    silhouette_scores.append(sil_score)
    print(f"  K={k}: Inertia={km.inertia_:,.0f}, Silhouette={sil_score:.4f}")

# %%
# Plot Elbow and Silhouette
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

axes[0].plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
axes[0].set_title('Elbow Method — Inertia vs K', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Number of Clusters (K)')
axes[0].set_ylabel('Inertia')
axes[0].grid(True, alpha=0.3)

axes[1].plot(K_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
axes[1].set_title('Silhouette Score vs K', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Number of Clusters (K)')
axes[1].set_ylabel('Silhouette Score')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '12_elbow_silhouette.png'), dpi=150, bbox_inches='tight')
plt.show()

# Find optimal K
optimal_k = list(K_range)[np.argmax(silhouette_scores)]
print(f"\n✅ Optimal K (by Silhouette Score): {optimal_k}")

# %% [markdown]
# **Inference:** The Elbow method shows diminishing returns in inertia reduction beyond a certain K.
# The Silhouette score helps identify the optimal K where clusters are most distinct and cohesive.

# %%
# Fit K-Means with optimal K
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10, max_iter=300)
kmeans_labels_sample = kmeans.fit_predict(X_km)

# Predict for all data
kmeans_labels_all = kmeans.predict(X_scaled)
df['kmeans_cluster'] = kmeans_labels_all

print(f"K-Means Clustering with K={optimal_k}")
print(f"\nCluster distribution:")
print(pd.Series(kmeans_labels_all).value_counts().sort_index())

# %%
# PCA for 2D visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_km)
print(f"PCA explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total variance explained: {pca.explained_variance_ratio_.sum():.4f}")

fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels_sample,
                     cmap='viridis', alpha=0.4, s=10)
# Plot centroids
centroids_pca = pca.transform(kmeans.cluster_centers_)
ax.scatter(centroids_pca[:, 0], centroids_pca[:, 1], c='red', marker='X',
           s=200, edgecolors='black', linewidths=2, label='Centroids')
ax.set_title(f'K-Means Clusters (K={optimal_k}) — PCA 2D Projection', fontsize=14, fontweight='bold')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
plt.colorbar(scatter, label='Cluster')
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '13_kmeans_pca.png'), dpi=150, bbox_inches='tight')
plt.show()

# %%
# Cluster Profiling
print("=" * 80)
print(f"K-MEANS CLUSTER PROFILES (K={optimal_k})")
print("=" * 80)

cluster_profiles = df.groupby('kmeans_cluster').agg(
    avg_ctc=('ctc', 'mean'),
    median_ctc=('ctc', 'median'),
    avg_experience=('years_of_experience', 'mean'),
    count=('ctc', 'count'),
    top_job=('job_position', lambda x: x.value_counts().index[0]),
    top_company=('company_hash', lambda x: x.value_counts().index[0])
).reset_index()

print(cluster_profiles.to_string(index=False))

# %%
# Visualize cluster profiles
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# CTC by cluster
cluster_ctc = df.groupby('kmeans_cluster')['ctc'].median()
axes[0].bar(cluster_ctc.index, cluster_ctc.values, color=plt.cm.viridis(np.linspace(0.2, 0.8, len(cluster_ctc))),
            edgecolor='black')
axes[0].set_title('Median CTC by Cluster', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Cluster')
axes[0].set_ylabel('Median CTC (INR)')
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/100000:.0f}L'))

# Experience by cluster
cluster_exp = df.groupby('kmeans_cluster')['years_of_experience'].mean()
axes[1].bar(cluster_exp.index, cluster_exp.values, color=plt.cm.plasma(np.linspace(0.2, 0.8, len(cluster_exp))),
            edgecolor='black')
axes[1].set_title('Avg Years of Experience by Cluster', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Cluster')
axes[1].set_ylabel('Avg Years of Experience')

# Count by cluster
cluster_count = df.groupby('kmeans_cluster').size()
axes[2].bar(cluster_count.index, cluster_count.values, color=plt.cm.cool(np.linspace(0.2, 0.8, len(cluster_count))),
            edgecolor='black')
axes[2].set_title('Cluster Sizes', fontsize=13, fontweight='bold')
axes[2].set_xlabel('Cluster')
axes[2].set_ylabel('Count')

plt.suptitle('K-Means Cluster Profiles', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '14_kmeans_profiles.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 4.4 Hierarchical Clustering

# %%
# Use a smaller sample for hierarchical clustering (it's O(n²) in memory)
np.random.seed(42)
sample_size_hc = min(8000, len(X_scaled))
sample_indices_hc = np.random.choice(len(X_scaled), sample_size_hc, replace=False)
X_hc = X_scaled[sample_indices_hc]
print(f"Hierarchical Clustering sample size: {X_hc.shape[0]}")

# %%
# Dendrogram
print("Computing linkage matrix for dendrogram...")
Z = linkage(X_hc, method='ward', metric='euclidean')

fig, ax = plt.subplots(figsize=(16, 7))
dendrogram(Z, truncate_mode='lastp', p=30, leaf_rotation=90, leaf_font_size=10,
           show_contracted=True, ax=ax, color_threshold=0.7 * max(Z[:, 2]))
ax.set_title('Hierarchical Clustering Dendrogram (Ward Linkage)', fontsize=14, fontweight='bold')
ax.set_xlabel('Cluster Size')
ax.set_ylabel('Distance')
ax.axhline(y=0.7 * max(Z[:, 2]), color='r', linestyle='--', label='Cut threshold')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '15_dendrogram.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# **Inference:** The dendrogram shows the hierarchical merging of clusters. The red dashed line
# suggests a natural cut point. We use the same number of clusters as K-Means for fair comparison.

# %%
# Agglomerative Clustering with optimal K
agg_cluster = AgglomerativeClustering(n_clusters=optimal_k, linkage='ward')
hc_labels = agg_cluster.fit_predict(X_hc)

print(f"Hierarchical Clustering with K={optimal_k}")
print(f"\nCluster distribution:")
print(pd.Series(hc_labels).value_counts().sort_index())

# Silhouette score for hierarchical clustering
hc_sil = silhouette_score(X_hc, hc_labels, sample_size=min(5000, len(X_hc)), random_state=42)
km_sil = silhouette_score(X_km, kmeans_labels_sample, sample_size=min(5000, len(X_km)), random_state=42)
print(f"\nSilhouette Score Comparison:")
print(f"  K-Means:      {km_sil:.4f}")
print(f"  Hierarchical: {hc_sil:.4f}")

# %%
# Visualize Hierarchical Clustering using PCA
pca_hc = PCA(n_components=2, random_state=42)
X_hc_pca = pca_hc.fit_transform(X_hc)

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# K-Means
axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels_sample,
                cmap='viridis', alpha=0.4, s=10)
axes[0].set_title(f'K-Means (K={optimal_k}, Sil={km_sil:.3f})', fontsize=13, fontweight='bold')
axes[0].set_xlabel('PC1')
axes[0].set_ylabel('PC2')

# Hierarchical
scatter2 = axes[1].scatter(X_hc_pca[:, 0], X_hc_pca[:, 1], c=hc_labels,
                           cmap='viridis', alpha=0.4, s=10)
axes[1].set_title(f'Hierarchical (K={optimal_k}, Sil={hc_sil:.3f})', fontsize=13, fontweight='bold')
axes[1].set_xlabel('PC1')
axes[1].set_ylabel('PC2')

plt.suptitle('K-Means vs Hierarchical Clustering Comparison', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '16_kmeans_vs_hierarchical.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# **Inference:** Both K-Means and Hierarchical clustering produce meaningful clusters.
# The silhouette scores allow us to compare which algorithm produces more cohesive and
# well-separated clusters for this dataset.

# %% [markdown]
# ---
# ## 5. Actionable Insights & Recommendations

# %% [markdown]
# ### 5.1 Cluster Profiles Summary

# %%
print("=" * 80)
print("📊 FINAL CLUSTER PROFILES SUMMARY")
print("=" * 80)

for cluster_id in sorted(df['kmeans_cluster'].unique()):
    cluster_data = df[df['kmeans_cluster'] == cluster_id]
    print(f"\n{'─' * 60}")
    print(f"CLUSTER {cluster_id} ({len(cluster_data):,} learners, {len(cluster_data)/len(df)*100:.1f}%)")
    print(f"{'─' * 60}")
    print(f"  💰 Avg CTC: ₹{cluster_data['ctc'].mean():,.0f} | Median CTC: ₹{cluster_data['ctc'].median():,.0f}")
    print(f"  📅 Avg Experience: {cluster_data['years_of_experience'].mean():.1f} years")
    print(f"  🏢 Top Companies: {', '.join(cluster_data['company_hash'].value_counts().head(3).index)}")
    print(f"  💼 Top Jobs: {', '.join(cluster_data['job_position'].value_counts().head(3).index)}")
    print(f"  📊 Tier 1 (Top earners): {(cluster_data['tier'] == 1).sum()} ({(cluster_data['tier'] == 1).mean()*100:.1f}%)")

# %% [markdown]
# ### 5.2 Key Findings

# %%
# Which companies pay best?
print("=" * 80)
print("🏢 TOP 10 COMPANIES BY MEDIAN CTC (min 10 employees)")
print("=" * 80)
top_paying = summary_c[summary_c['count_c'] >= 10].nlargest(10, 'median_ctc_c')[
    ['company_hash', 'median_ctc_c', 'avg_ctc_c', 'count_c']
]
top_paying.columns = ['Company', 'Median CTC', 'Avg CTC', 'Employees']
print(top_paying.to_string(index=False))

# %%
# Which job positions command highest CTC?
print("\n" + "=" * 80)
print("💼 TOP 10 JOB POSITIONS BY MEDIAN CTC (min 50 learners)")
print("=" * 80)
job_stats = df.groupby('job_position').agg(
    median_ctc=('ctc', 'median'),
    avg_ctc=('ctc', 'mean'),
    count=('ctc', 'count')
).reset_index()
top_jobs_ctc = job_stats[job_stats['count'] >= 50].nlargest(10, 'median_ctc')
print(top_jobs_ctc.to_string(index=False))

# %%
# Experience vs CTC relationship
print("\n" + "=" * 80)
print("📈 CTC BY EXPERIENCE BAND")
print("=" * 80)
exp_ctc = df.groupby('experience_band').agg(
    median_ctc=('ctc', 'median'),
    avg_ctc=('ctc', 'mean'),
    count=('ctc', 'count')
).reset_index()
print(exp_ctc.to_string(index=False))

# %%
# Final visualization: CTC by Experience Band
fig, ax = plt.subplots(figsize=(12, 6))
exp_ctc_plot = df.groupby('experience_band', observed=True)['ctc'].median()
exp_ctc_plot.plot(kind='bar', ax=ax, color='steelblue', edgecolor='black', alpha=0.8)
ax.set_title('Median CTC by Experience Band', fontsize=14, fontweight='bold')
ax.set_xlabel('Experience Band')
ax.set_ylabel('Median CTC (INR)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/100000:.0f}L'))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '17_ctc_by_experience.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 5.3 Recommendations

# %% [markdown]
# #### 🎓 Recommendations for Scaler Learners
#
# 1. **Target Top-Paying Companies:** Focus on companies identified in Tier 1 clusters.
#    These companies consistently offer higher CTCs across all roles and experience levels.
#
# 2. **Specialize in High-Value Roles:** Backend Engineering, FullStack Development, and
#    Data Science roles command premium CTCs. Learners should align their course choices accordingly.
#
# 3. **Experience Matters, but Strategically:** CTC generally increases with experience,
#    but the jump is more significant when combined with the right company and role.
#    Lateral moves to top companies early in one's career can compound earnings growth.
#
# 4. **Class 1 vs Class 3 Gap:** Learners in the same company and role can have vastly
#    different CTCs. Negotiation skills, specialization, and certifications can help
#    bridge this gap.
#
# 5. **5-7 Year Sweet Spot:** Mid-career professionals (5-7 years experience) at
#    top companies show the highest earning potential vs. their experience cohort.
#
# #### 🏢 Recommendations for Scaler Business
#
# 1. **Course Alignment:** Design courses targeting the highest-paying job positions
#    (Backend, FullStack, Data Science) to maximize learner ROI and satisfaction.
#
# 2. **Placement Partnerships:** Strengthen partnerships with top-tier companies
#    identified in the cluster analysis to improve placement outcomes.
#
# 3. **Segment Marketing:** Use cluster profiles to create targeted marketing campaigns:
#    - Fresh graduates → entry-level programs
#    - 3-5 year professionals → career acceleration programs
#    - 7+ year professionals → leadership/specialization tracks
#
# 4. **Success Metrics:** Track learner progression from Class 3 to Class 1 within
#    their company-role groups as a key impact metric.
#
# 5. **Salary Benchmarking:** Provide learners with cluster-based salary benchmarks
#    so they know what to expect and negotiate for in their specific segment.

# %%
print("=" * 80)
print("✅ SCALER CLUSTERING CASE STUDY COMPLETE")
print("=" * 80)
print(f"\nTotal images saved: {len(os.listdir(IMG_DIR))}")
print(f"Images directory: {IMG_DIR}/")
for img in sorted(os.listdir(IMG_DIR)):
    print(f"  📊 {img}")
