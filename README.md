# Universal LLM Hallucination Detection & Verification Middleware

### Claim-Level Fact Verification for More Reliable LLM-Generated Responses

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/AI-NLP%20%7C%20NLI-purple" />
  <img src="https://img.shields.io/badge/Status-Active%20Development-orange" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

## Overview

Large Language Models (LLMs) can generate responses that sound convincing but contain factually incorrect, unsupported, or misleading information. This problem, commonly known as **LLM hallucination**, creates reliability challenges in applications that depend on accurate information.

**Universal LLM Hallucination Detection & Verification Middleware** is an AI-powered fact-verification system designed to evaluate LLM-generated responses at the individual claim level.

Instead of treating an entire response as one unit, the system extracts factual claims, retrieves relevant evidence, and evaluates whether each claim is supported, contradicted, or uncertain.

The long-term objective is to develop a reusable verification layer that can be integrated into different LLM-powered applications through an API.

## Key Capabilities

- **Claim-Level Extraction:** Breaks generated responses into individual factual claims.
- **Semantic Evidence Retrieval:** Uses sentence embeddings and cosine similarity to retrieve relevant knowledge-base passages.
- **Natural Language Inference:** Applies an NLI cross-encoder to classify evidence-claim relationships.
- **Numerical Consistency Checks:** Identifies potential numerical conflicts between claims and retrieved evidence.
- **Evidence-Based Verification:** Associates verification results with retrieved passages and their source metadata.
- **Performance Evaluation:** Compares multiple verification strategies using standard classification metrics.
- **Interactive Dashboard:** Provides a Streamlit interface for testing and inspecting verification results.

## System Architecture

```mermaid
flowchart TD
    A["LLM-Generated Response"] --> B["Claim Extraction"]
    B --> C["Individual Factual Claims"]
    C --> D["Semantic Retrieval"]
    D --> E["Knowledge Base"]
    E --> F["Relevant Evidence"]
    F --> G["NLI Verification"]
    G --> H["Numerical Consistency Check"]
    H --> I["Claim Classification"]
    I --> J["Verification Report"]

    J --> K["Supported"]
    J --> L["Contradicted"]
    J --> M["Uncertain"]
```

## Verification Pipeline

| Stage | Component | Responsibility |
|---|---|---|
| 1 | Claim Extractor | Identifies factual claims in a response |
| 2 | Evidence Retriever | Retrieves relevant passages using semantic similarity |
| 3 | NLI Verifier | Evaluates entailment, contradiction, and neutrality |
| 4 | Consistency Checker | Detects numerical inconsistencies |
| 5 | Decision Engine | Assigns a verification status to each claim |
| 6 | Evaluation Module | Measures performance across test cases |

### Claim Classification

Each extracted claim receives one of three outcomes:

- **SUPPORTED:** Retrieved evidence provides sufficient support for the claim.
- **CONTRADICTED:** Retrieved evidence indicates that the claim conflicts with available information.
- **UNCERTAIN:** Available evidence is insufficient to establish whether the claim is correct.

An important design principle is that a lack of evidence does not automatically mean a claim is false.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| NLP & Embeddings | Sentence Transformers |
| Semantic Retrieval | all-MiniLM-L6-v2 |
| Natural Language Inference | cross-encoder/nli-deberta-v3-small |
| Machine Learning | PyTorch, Scikit-learn, NumPy |
| Data Processing | Pandas |
| Dashboard | Streamlit |
| API Layer | FastAPI (planned) |
| LLM Integration | Groq API (planned) |

## Project Structure

```text
hallucination-detector/
│
├── app.py
│
├── data/
│   ├── knowledge_base.json
│   └── test_claims.json
│
├── src/
│   ├── __init__.py
│   ├── claim_extractor.py
│   ├── retriever.py
│   ├── verifier.py
│   └── consistency.py
│
├── tests/
│   └── evaluate.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/tanishkasrivastava00/hallucination-detector.git
cd hallucination-detector
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

The first execution may take additional time because the required transformer models need to be downloaded.

## Evaluation Methodology

The project includes an evaluation module designed to compare different approaches to hallucination detection.

The implemented evaluation strategies include:

1. Keyword Overlap
2. Semantic Similarity Threshold
3. Retrieval + Natural Language Inference
4. Retrieval + NLI + Numerical Consistency

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall classification correctness |
| Macro F1-Score | Evaluates performance across classes |
| Average Latency | Measures average verification time |

Evaluation results are generated from the project's test dataset. Quantitative performance claims will be added after reproducible experiments have been completed.

## Current Development Status

### Implemented

- [x] Claim extraction
- [x] Embedding-based semantic retrieval
- [x] Knowledge-base integration
- [x] NLI-based claim verification
- [x] Numerical consistency checks
- [x] Supported / Contradicted / Uncertain classification
- [x] Streamlit verification dashboard
- [x] Baseline evaluation module

### In Development / Planned

- [ ] FastAPI-based verification service
- [ ] Groq-powered LLM response generation
- [ ] Provider-independent LLM integration
- [ ] Automated regeneration of unsupported responses
- [ ] Bounded retry and safe response withholding
- [ ] Expanded benchmark datasets and comparative evaluation
- [ ] Improved claim extraction and source reliability assessment

## Design Considerations & Limitations

- Verification quality depends on the coverage and reliability of the knowledge base.
- Semantic similarity alone cannot establish factual correctness.
- NLI models can make classification errors, particularly with complex or ambiguous statements.
- Numerical consistency checks do not cover every possible factual inconsistency.
- The current implementation is a prototype and should not be treated as a guarantee of factual accuracy.
- API-based integration and automated response regeneration are planned extensions, not current dashboard capabilities.

## Future Direction

The project aims to evolve from an interactive verification prototype into a reusable middleware service capable of:

- Intercepting LLM-generated responses within applications that integrate the API.
- Performing claim-level verification before releasing responses.
- Supplying evidence-based correction instructions for response regeneration.
- Withholding responses that remain