# 🧠 Domain-Specific Small Language Model (SLM) — Finance & Banking Edition

A fully functional, minimal Small Language Model built from scratch in pure PyTorch.
Trained on enterprise domain datasets including Spring Boot, BDD/Unit tests, CI/CD pipelines,
Python projects, AWS/Azure deployments, security best practices, agentic AI tools, and
financial/banking production code.

---

## 📁 Project Structure

```
domain_sml/
│
├── model.py          ← Transformer architecture (attention, FFN, blocks)
├── tokenizer.py      ← Character-level tokenizer with special tokens
├── dataset.py        ← Data loading, tokenizing, train/val split
├── trainer.py        ← Training loop, LR schedule, checkpointing
├── train.py          ← Main entry point for training
├── generate.py       ← Text generation / inference
│
├── data/             ← Put your .txt training files here
│   ├── springboot/
│   ├── bdd_tests/
│   ├── unit_tests/
│   ├── finance/
│   ├── cicd/
│   ├── python/
│   ├── prod_deployments/
│   ├── cloud/
│   ├── security/
│   └── agentic_ai/
│
├── checkpoints/      ← Saved model weights go here
├── logs/             ← Loss history JSON files
│
└── requirements.txt
```

---

## ☁️ Running on Google Colab

### Step 1 — Open a New Colab Notebook

Go to [https://colab.research.google.com](https://colab.research.google.com) and create a new notebook.

### Step 2 — Enable GPU Runtime

```
Runtime → Change runtime type → Hardware accelerator → T4 GPU (free) or A100 (Colab Pro)
```

### Step 3 — Mount Google Drive (for persistent storage)

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Step 4 — Upload and Extract the Project

```python
# Option A: Upload zip directly
from google.colab import files
uploaded = files.upload()  # Upload domain_sml.zip

import zipfile
with zipfile.ZipFile('domain_sml.zip', 'r') as z:
    z.extractall('/content/domain_sml')

%cd /content/domain_sml
```

```python
# Option B: Clone from GitHub (if repo is hosted)
!git clone https://github.com/YOUR_USERNAME/domain_sml.git
%cd domain_sml
```

### Step 5 — Install Dependencies

```python
!pip install -r requirements.txt -q
```

### Step 6 — Upload Your Training Data

```python
import os
os.makedirs('/content/domain_sml/data', exist_ok=True)

# Upload your .txt domain files
from google.colab import files
uploaded = files.upload()

# Move uploaded files to data folder
import shutil
for fname in uploaded.keys():
    shutil.move(fname, f'/content/domain_sml/data/{fname}')
```

### Step 7 — Train the Model

```python
# Quick test (CPU, ~5 min)
!python train.py --data data/combined_domain.txt --epochs 5 --d_model 128 --n_layers 4

# Recommended for Finance/Banking domain (GPU T4, ~1-2 hrs)
!python train.py \
  --data data/combined_domain.txt \
  --epochs 20 \
  --d_model 512 \
  --n_layers 12 \
  --n_heads 8 \
  --seq_len 256 \
  --batch_size 64 \
  --lr 3e-4

# High quality model (GPU A100 / Colab Pro, ~4-6 hrs)
!python train.py \
  --data data/combined_domain.txt \
  --epochs 50 \
  --d_model 768 \
  --n_layers 12 \
  --n_heads 12 \
  --seq_len 512 \
  --batch_size 128 \
  --lr 2e-4
```

### Step 8 — Save Checkpoints to Google Drive

```python
import shutil
shutil.copytree(
    '/content/domain_sml/checkpoints',
    '/content/drive/MyDrive/domain_sml_checkpoints'
)
print("Checkpoints saved to Google Drive!")
```

### Step 9 — Generate Text / Inference

```python
!python generate.py --prompt "public class PaymentService" --temp 0.7
!python generate.py --prompt "Scenario: Given a customer account" --temp 0.5
!python generate.py --prompt "def calculate_risk_score" --temp 0.6
!python generate.py --prompt "stage('Deploy to Production')" --temp 0.4
```

### Step 10 — Resume Training After Colab Timeout

```python
# Copy checkpoint back from Drive before resuming
shutil.copytree(
    '/content/drive/MyDrive/domain_sml_checkpoints',
    '/content/domain_sml/checkpoints'
)

!python train.py \
  --data data/combined_domain.txt \
  --resume checkpoints/best_model.pt \
  --epochs 30
```

---

## 🗂️ Domain Training Datasets

### How to Prepare Each Domain

#### 1. Spring Boot Java Projects
```bash
# Collect all Java source files
find /path/to/springboot/projects -name "*.java" | xargs cat > data/springboot.txt
find /path/to/springboot/projects -name "*.xml" -o -name "*.yml" -o -name "*.properties" | xargs cat >> data/springboot.txt

# Include annotations, controllers, services, repositories
# Include application.yml / pom.xml files for context
```
**What to include:** `@RestController`, `@Service`, `@Repository` classes, configuration files,
exception handlers, DTOs, entity classes, Spring Security configs.

#### 2. BDD Test Cases
```bash
find /path/to/tests -name "*.feature" | xargs cat > data/bdd_tests.txt
find /path/to/tests -name "*Steps.java" | xargs cat >> data/bdd_tests.txt
# Include Cucumber/Gherkin feature files + step definitions
```
**What to include:** Gherkin `.feature` files, Cucumber step definitions, scenario outlines,
Given/When/Then patterns, test data tables.

#### 3. Unit Test Cases
```bash
find /path/to/projects -name "*Test.java" -o -name "*Spec.java" | xargs cat > data/unit_tests.txt
find /path/to/projects -name "*test*.py" | xargs cat >> data/unit_tests.txt
# Include JUnit, Mockito, pytest, unittest files
```
**What to include:** JUnit 5 tests, Mockito mocks, assertion patterns, parameterized tests,
pytest fixtures, test coverage patterns.

#### 4. Financial Business Cases
```bash
cat financial_rules.txt investment_logic.txt risk_models.txt compliance_docs.txt > data/finance.txt
# Include domain documentation, business rules, financial logic
```
**What to include:** Loan origination logic, interest calculation, risk scoring models,
KYC/AML compliance rules, SWIFT/ISO 20022 message formats, transaction processing rules,
regulatory reporting (Basel III, IFRS 9), fraud detection patterns.

#### 5. CI/CD Pipelines
```bash
find /path/to/repos -name "Jenkinsfile" | xargs cat > data/cicd.txt
find /path/to/repos -name ".gitlab-ci.yml" | xargs cat >> data/cicd.txt
find /path/to/repos -name "*.github/workflows/*.yml" | xargs cat >> data/cicd.txt
# Include GitHub Actions, Jenkins, GitLab CI, Azure DevOps pipelines
```
**What to include:** Pipeline stages (build/test/deploy), Docker build steps, environment
promotion patterns, rollback strategies, approval gates, notification configs.

#### 6. Python Projects
```bash
find /path/to/python -name "*.py" | xargs cat > data/python.txt
# Exclude __pycache__, .venv
grep -v "^#!" data/python.txt > data/python_clean.txt
```
**What to include:** Data pipeline scripts, API clients, ML preprocessing, configuration
management, logging patterns, error handling, type hints, docstrings.

#### 7. Best Practices from Production Code Deployments
```bash
cat deployment_runbooks.txt incident_reports.txt postmortems.txt > data/prod_deployments.txt
# Include SRE docs, runbooks, deployment checklists
```
**What to include:** Blue/green deployment patterns, canary releases, feature flags, health
check endpoints, graceful shutdown patterns, circuit breakers, retry logic,
zero-downtime migration scripts.

#### 8. AWS and Azure Code Deployments
```bash
find /path -name "*.tf" | xargs cat > data/cloud.txt          # Terraform
find /path -name "*.yaml" -path "*/cloudformation/*" | xargs cat >> data/cloud.txt
find /path -name "*.bicep" -o -name "*.arm.json" | xargs cat >> data/cloud.txt
find /path -name "*.yml" -path "*/.github/workflows/*" | xargs cat >> data/cloud.txt
```
**What to include:** Terraform modules (EKS, RDS, Lambda, API Gateway), CloudFormation stacks,
Azure Bicep templates, IAM policies, VPC configurations, Auto Scaling groups,
Azure AKS/ACI deployments, ARM templates.

#### 9. Best Security Practices
```bash
cat owasp_guidelines.txt security_checklists.txt pen_test_reports.txt > data/security.txt
find /path -name "SecurityConfig.java" | xargs cat >> data/security.txt
find /path -name "*security*.py" | xargs cat >> data/security.txt
```
**What to include:** Spring Security configurations, OAuth2/JWT implementations, input validation,
SQL injection prevention, secrets management (HashiCorp Vault, AWS Secrets Manager),
encryption patterns, OWASP Top 10 mitigations, PCI-DSS compliance patterns.

#### 10. Agentic AI Tools
```bash
cat langchain_agents.py autogen_workflows.py crewai_tasks.py > data/agentic_ai.txt
# Include agent definitions, tool configs, prompt templates, memory patterns
```
**What to include:** LangChain agent definitions, AutoGen conversation patterns, CrewAI task
workflows, tool calling schemas, RAG pipelines, memory management, agent orchestration,
function calling patterns.

---

## 🏦 Combining for Finance & Banking Quality Training

### Merge and Clean All Datasets

```python
# combine_datasets.py — run this before training
import os, re

DOMAIN_FILES = {
    "springboot":       "data/springboot.txt",
    "bdd_tests":        "data/bdd_tests.txt",
    "unit_tests":       "data/unit_tests.txt",
    "finance":          "data/finance.txt",
    "cicd":             "data/cicd.txt",
    "python":           "data/python.txt",
    "prod_deployments": "data/prod_deployments.txt",
    "cloud":            "data/cloud.txt",
    "security":         "data/security.txt",
    "agentic_ai":       "data/agentic_ai.txt",
}

# Weights — finance and security get more emphasis for banking use
DOMAIN_WEIGHTS = {
    "finance":          3,   # 3x repetition for core finance domain
    "security":         2,   # 2x for security-critical banking patterns
    "springboot":       2,   # 2x for primary Java backend stack
    "bdd_tests":        1,
    "unit_tests":       1,
    "cicd":             1,
    "python":           1,
    "prod_deployments": 2,
    "cloud":            1,
    "agentic_ai":       1,
}

combined = []
for domain, filepath in DOMAIN_FILES.items():
    if not os.path.exists(filepath):
        print(f"[SKIP] {filepath} not found")
        continue
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    weight = DOMAIN_WEIGHTS.get(domain, 1)
    combined.extend([text] * weight)
    print(f"[OK] {domain}: {len(text):,} chars (weight={weight}x)")

full_text = "\n\n".join(combined)

# Basic cleaning
full_text = re.sub(r'\r\n', '\n', full_text)          # normalize line endings
full_text = re.sub(r'\n{4,}', '\n\n\n', full_text)    # collapse blank lines
full_text = re.sub(r'[ \t]+\n', '\n', full_text)      # trailing whitespace

with open("data/combined_domain.txt", "w", encoding="utf-8") as f:
    f.write(full_text)

print(f"\n✅ Combined dataset: {len(full_text):,} characters")
print(f"   Saved to: data/combined_domain.txt")
```

---

## 🎛️ Recommended Training Configs for Finance & Banking

### Tier 1: Fast Prototype (Colab Free, T4 GPU, ~30 min)
```bash
python train.py \
  --data data/combined_domain.txt \
  --d_model 256 --n_layers 6 --n_heads 8 \
  --seq_len 256 --epochs 15 --batch_size 64 --lr 3e-4
```

### Tier 2: Production Quality (Colab Pro, A100, ~3-4 hrs) ⭐ Recommended
```bash
python train.py \
  --data data/combined_domain.txt \
  --d_model 512 --n_layers 12 --n_heads 8 \
  --seq_len 512 --epochs 30 --batch_size 128 --lr 2e-4
```

### Tier 3: Best Quality (Multi-session with resume, ~10+ hrs)
```bash
python train.py \
  --data data/combined_domain.txt \
  --d_model 768 --n_layers 12 --n_heads 12 \
  --seq_len 512 --epochs 50 --batch_size 128 --lr 1e-4

# Resume after Colab timeout
python train.py --resume checkpoints/best_model.pt --epochs 50 \
  --data data/combined_domain.txt --d_model 768 --n_layers 12 --n_heads 12
```

---

## 📊 Model Size Guide

| Config              | Params | GPU Needed       | Train Time    | Finance Quality |
|---------------------|--------|------------------|---------------|-----------------|
| Tiny  (d=128, L=4)  | ~3M    | CPU / Colab Free | Minutes       | ⭐              |
| Small (d=256, L=6)  | ~10M   | T4 GPU           | 30–60 min     | ⭐⭐            |
| Medium (d=512, L=12)| ~50M   | T4 / A100        | 2–4 hours     | ⭐⭐⭐          |
| Large (d=768, L=12) | ~117M  | A100 (Pro)       | 8–12 hours    | ⭐⭐⭐⭐        |

---

## 🏗️ Architecture Overview

```
Input Token IDs  (B, T)
       │
       ▼
Token Embedding  +  Positional Embedding
       │
       ▼
┌─────────────────────────┐
│   Transformer Block  ×N  │
│                         │
│  ┌─ RMSNorm            │
│  ├─ Causal Self-Attention│  ← "How do tokens relate?"
│  └─ Residual Add        │
│                         │
│  ┌─ RMSNorm            │
│  ├─ Feed-Forward (FFN)  │  ← "What does each token mean?"
│  └─ Residual Add        │
└─────────────────────────┘
       │
       ▼
  RMSNorm → Linear Head
       │
       ▼
  Logits  (B, T, vocab_size)
       │
       ▼
  Next Token Probabilities
```

---

## 💡 Finance & Banking Inference Examples

```bash
# Generate Spring Boot payment controller code
python generate.py --prompt "@RestController
public class PaymentController" --temp 0.5

# Generate BDD test for KYC workflow
python generate.py --prompt "Scenario: Customer KYC verification
  Given a new customer with ID" --temp 0.4

# Generate risk scoring logic
python generate.py --prompt "def calculate_credit_risk_score(customer_profile):" --temp 0.6

# Generate CI/CD pipeline for banking app
python generate.py --prompt "stage('Security Scan') {
  steps {" --temp 0.4

# Generate AWS deployment for financial service
python generate.py --prompt "resource \"aws_rds_cluster\" \"banking_db\"" --temp 0.3

# Generate security config
python generate.py --prompt "@Configuration
public class SecurityConfig extends WebSecurityConfigurerAdapter" --temp 0.5
```

---

## 🔬 Key Concepts in the Code

| File          | Key Concept                                              |
|---------------|----------------------------------------------------------|
| `model.py`    | `CausalSelfAttention` — how tokens attend to each other  |
| `model.py`    | `RMSNorm` — stabilizes training                          |
| `model.py`    | `generate()` — temperature + top-k sampling              |
| `trainer.py`  | `cosine_lr_schedule()` — warm up then decay LR           |
| `dataset.py`  | Sliding window over tokens                               |
| `tokenizer.py`| Character → integer mapping                              |


---

## 🧪 Experiment Ideas for Finance Domain

1. **Weighted domain sampling** — oversample finance and security data during training
2. **Prompt templates** — prepend `[FINANCE]`, `[SECURITY]`, `[JAVA]` tags to steer generation
3. **Swap tokenizer** — replace CharTokenizer with a BPE tokenizer for better code tokenization
4. **Fine-tune in stages** — train on general code first, then fine-tune on finance-specific data
5. **Increase seq_len** — use 512+ for longer banking workflow generation

---

Happy training! 🎉
