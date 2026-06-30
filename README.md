# Bayesian Uncertainty Propagation for Agentic RAG Pipelines

Code for the paper: "Bayesian Uncertainty Propagation for Agentic RAG Pipelines:
A Proof-of-Concept Study on Multi-Hop Question Answering"

Louis Donaldson, Connor Walker, Koorosh Aslansefat, Yiannis Papadopoulos
University of Hull

---

## Overview

This repository implements an uncertainty-aware agentic RAG framework in which
a four-node pipeline (Planner, Retriever, Evaluator, Generator) produces
per-node uncertainty signals that are propagated through a Bayesian Network to
estimate system-level confidence.

---

## Pipeline

User Question -> Planner -> Retriever -> Evaluator -> Generator -> Answer
                   |                        |               |
          Semantic Divergence       Iteration Count      P(True)
                   |                        |               |
                        Bayesian Network (OR gate)
                                   |
                         P(Overall = FAIL)

---

## Uncertainty Signals

Node          | Signal                        | Method
--------------|-------------------------------|-------------------------
Planner       | Wasserstein semantic divergence| PCA + W1 distance
Evaluator     | Wasserstein semantic divergence| PCA + W1 distance
Generator     | P(True) self-evaluation       | Token logprob
Overall       | BN posterior                  | Deterministic OR gate

---

## Evaluation

Benchmarks : StrategyQA and HotpotQA (200 samples each)
Models     : GPT-3.5-Turbo and GPT-4.1-Nano
Metrics    : AUROC, AUARC, ECE, Brier Score
Baseline   : UProp (Duan et al., 2025)

---

## Requirements

pip install openai pyagrum langchain langgraph wikipedia scipy scikit-learn matplotlib datasets

An OpenAI API key is required. Set it as an environment variable:

export OPENAI_API_KEY=your_key_here

---

## Usage

# Run on StrategyQA
python strategyqa_pipeline.py

# Run on HotpotQA
python rag_pipeline_refactored.py

---

## Citation

If you use this code, please cite:

@inproceedings{donaldson2026bayesian,
  title     = {Bayesian Uncertainty Propagation for Agentic RAG Pipelines:
               A Proof-of-Concept Study on Multi-Hop Question Answering},
  author    = {Donaldson, Louis and Walker, Connor and
               Aslansefat, Koorosh and Papadopoulos, Yiannis},
  booktitle = {ICMIAM 2026},
  year      = {2026}
}
