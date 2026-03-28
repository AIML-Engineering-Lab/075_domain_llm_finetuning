# 🔬 P075 — Domain-Specific LLM Fine-Tuning Platform

> **Enterprise LLM fine-tuning platform with SFT (LoRA/QLoRA), DPO alignment, hybrid RAG (dense+BM25+reranker), FastAPI serving <500ms P95, multi-tenant governance, and hallucination detection.**

---

## 📊 Key Results

| Metric | Value |
|--------|-------|
| Task Accuracy | **≥90%** |
| F1-Score | **≥85%** |
| Hallucination Rate | **≤1%** |
| P95 Latency | **<500ms** |
| Methods | **SFT + DPO + RAG** |


---

## 🛠️ Tech Stack

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.12+ | Core language |
| PyTorch + Transformers | 2.3+ / 4.40+ | Model training framework |
| PEFT (LoRA/QLoRA) | 0.10+ | Parameter-efficient fine-tuning |
| TRL | 0.8+ | SFT + DPO training |
| LangChain | 0.2+ | RAG pipeline with cross-encoder reranker |
| FastAPI | 0.115+ | Production serving with streaming |
| MLflow | 2.12+ | Experiment tracking & model registry |
| Docker | Latest | Containerized deployment |
| BM25 + FAISS | Latest | Hybrid retrieval (sparse + dense) |
| Guardrails | Custom | Hallucination detection + PII redaction |


---

## 🚀 Getting Started

```bash
git clone https://github.com/AIML-Engineering-Lab/075_domain_llm_finetuning.git
cd 075_domain_llm_finetuning
pip install -r requirements.txt
```

---

## 📜 License

MIT License — AIML Engineering Lab
