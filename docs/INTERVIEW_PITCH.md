# Interview Elevator Pitch — Drugstore Recommendation System

> Versions in Portuguese and English. Aim for ~90 seconds of natural speech.

---

## 🇧🇷 Versão em Português

> **"Me fale sobre um projeto relevante que você desenvolveu."**

Desenvolvi um **sistema de recomendação de produtos para um e-commerce de farmácia**, end-to-end — do feature engineering até o deploy em produção com monitoramento.

A arquitetura segue o **padrão de duas etapas** usado por empresas como YouTube e Amazon. Na primeira etapa, um modelo **Two-Tower** em PyTorch gera embeddings de usuários e produtos no mesmo espaço vetorial. Usando um índice FAISS, consigo recuperar os 100 produtos mais relevantes entre milhões em menos de 5 milissegundos.

Na segunda etapa, um modelo **LightGBM com LambdaMART** faz o re-ranking desses candidatos usando features mais ricas — afinidade de categoria, sensibilidade a preço, score de reposição, sazonalidade, e sinais de negócio como margem e estoque.

As features são servidas de forma consistente entre treino e inferência usando **Feast** como Feature Store, evitando training-serving skew. O tracking de experimentos é feito com **MLflow**, e o serving é via **FastAPI** com uma alternativa em **BentoML** que faz adaptive batching para otimizar uso de GPU.

Para garantir qualidade em produção, implementei **monitoramento com Prometheus** — latência P99, throughput, drift de features — com alertas configurados. O sistema tem **CI/CD com GitHub Actions** incluindo canary deployment e quality gate no retraining automático. Também implementei um módulo de **A/B testing** com Thompson Sampling para experimentos de modelos, e **testes de carga com Locust** com validação de SLA.

Um diferencial do domínio de farmácia é o **score de reposição**: o sistema prevê quando o cliente vai precisar recomprar um produto baseado no ciclo de compras dele, e proativamente sugere a recompra no momento certo.

---

## 🇺🇸 English Version

> **"Tell me about a relevant project you've built."**

I built an **end-to-end product recommendation system for a drugstore e-commerce**, covering everything from feature engineering to production deployment with full observability.

The architecture follows the **two-stage retrieval-ranking pattern** used by YouTube and Amazon. In the first stage, a **Two-Tower neural network** in PyTorch maps users and products into a shared embedding space. Using a FAISS ANN index, I retrieve the top 100 candidates from millions of products in under 5 milliseconds.

In the second stage, a **LightGBM LambdaMART ranker** re-scores those candidates with richer features — category affinity, price sensitivity, replenishment score, seasonality, and business signals like margin and stock level.

Features are served consistently between training and inference using **Feast** as a Feature Store, which prevents training-serving skew. Experiment tracking uses **MLflow**, and serving is through **FastAPI** with an alternative **BentoML** setup that does adaptive batching for GPU efficiency.

For production reliability, I implemented **Prometheus observability** — P99 latency, throughput, feature drift detection — with alerting rules. The system has **CI/CD with GitHub Actions** including canary deployment and a quality gate that only promotes retrained models if metrics improve. I also built an **A/B testing module** with Thompson Sampling for dynamic experiment allocation, and **Locust load tests** with SLA validation.

A drugstore-specific highlight is the **replenishment score**: the system predicts when a customer needs to re-buy a product based on their purchase cycle and proactively suggests it at the right time.

---

## Tips for the Interview

### If they ask "Why Two-Tower instead of X?"
> "Two-Tower lets me pre-compute product embeddings offline and only compute the user embedding at serving time. This makes retrieval sub-5ms even with millions of products. A cross-network like DCN would give better accuracy but requires computing features for every user-item pair — too slow for retrieval."

### If they ask "How do you handle cold-start users?"
> "Users with no interaction history fall back to popularity-based recommendations. The system detects cold-start by checking the feature store — if no features exist for that user_id, it serves the trending products. As the user interacts, features get pushed via Feast's push source, and they gradually get personalized results."

### If they ask "How do you know the model is working in production?"
> "Three layers: First, Prometheus tracks latency, throughput, and error rates with alerts for SLA violations. Second, drift detection using KS-tests on feature distributions — if input distributions shift, I get alerted before model quality degrades. Third, A/B testing with statistical rigor — every model change goes through an experiment with proper significance testing before full rollout."

### If they ask "What would you improve?"
> "Three things: First, I'd add a streaming feature pipeline with Kafka for real-time feature updates instead of batch. Second, I'd implement a Triton Inference Server setup for multi-model serving with GPU sharing. Third, I'd add a contextual bandit layer that personalizes not just what to recommend but how to present it — carousel order, card layout, timing."
