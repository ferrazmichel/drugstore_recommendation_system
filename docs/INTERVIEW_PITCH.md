# Interview Elevator Pitch — Drugstore Recommendation System

> Versions in Portuguese and English. Aim for ~90 seconds of natural speech.

---

## 🇧🇷 Versão em Português

> **"Me fale sobre um projeto relevante que você desenvolveu."**

Desenvolvi um **sistema de recomendação de produtos para um e-commerce de farmácia**, end-to-end — do feature engineering até o deploy em produção na Azure com monitoramento contínuo de ML.

A arquitetura segue o **padrão de duas etapas** usado por empresas como YouTube e Amazon. Na primeira etapa, um modelo **Two-Tower** em PyTorch gera embeddings de usuários e produtos no mesmo espaço vetorial de 64 dimensões. Usando um índice FAISS, consigo recuperar os candidatos mais relevantes em menos de 5 milissegundos.

O serving em produção é via **FastAPI** com um frontend SPA embutido, rodando em **Azure Container Apps**. O modelo atende recomendações personalizadas, complementares (co-purchase matrix) e de reposição.

O diferencial principal do projeto é o **sistema MLOps completo rodando em produção**. Um orquestrador em loop contínuo simula interações de e-commerce com cenários de drift realistas (sazonalidade, novas tendências), calcula métricas de recomendação (hit_rate@10, NDCG, coverage, diversity), executa **4 detectores de drift** (chi-quadrado para categorias, PSI para predições, KS-test para ratings, monitoramento de conceito) e dispara **retraining automático** quando drift é detectado.

O tracking de experimentos usa **MLflow** em servidor remoto na Azure com dois experiments separados (monitoramento diário e retraining). A visualização é feita com **Grafana** com 9 painéis de ML mostrando métricas em tempo real. O versionamento de modelos é automático — já foram criadas versões v1.0.1 e v1.0.2 automaticamente pelo pipeline.

Toda a stack roda em **5 Container Apps na Azure**: API (external), MLflow (external), Grafana (external), PostgreSQL (internal) e Orchestrator (background worker sem ingress). A infra usa ACR para imagens Docker e o deploy é feito via Azure CLI.

Um diferencial do domínio de farmácia é o **score de reposição**: o sistema prevê quando o cliente vai precisar recomprar um produto baseado no ciclo de compras dele, e proativamente sugere a recompra no momento certo.

---

## 🇺🇸 English Version

> **"Tell me about a relevant project you've built."**

I built an **end-to-end product recommendation system for a drugstore e-commerce**, covering everything from feature engineering to production deployment on Azure with continuous ML monitoring.

The architecture follows the **two-stage retrieval-ranking pattern** used by YouTube and Amazon. In the first stage, a **Two-Tower neural network** in PyTorch maps users and products into a shared 64-dimensional embedding space. Using a FAISS ANN index, I retrieve the most relevant candidates in under 5 milliseconds.

Production serving uses **FastAPI** with an embedded SPA frontend, running on **Azure Container Apps**. The model serves personalized recommendations, complementary products (co-purchase matrix), and replenishment suggestions.

The main differentiator is the **complete MLOps system running in production**. A continuous orchestrator loop simulates realistic e-commerce interactions with drift scenarios (seasonality, trending categories, new user cohorts), computes recommendation metrics (hit_rate@10, NDCG, coverage, diversity), runs **4 drift detectors** (chi-squared for categories, PSI for predictions, KS-test for ratings, concept drift monitoring), and triggers **automatic retraining** when drift is detected.

Experiment tracking uses a remote **MLflow** server on Azure with two separate experiments (daily monitoring and retraining). Visualization is done with **Grafana** showing 9 ML panels with real-time metrics. Model versioning is automatic — versions v1.0.1 and v1.0.2 were created automatically by the pipeline when drift was detected.

The full stack runs on **5 Azure Container Apps**: API (external), MLflow (external), Grafana (external), PostgreSQL (internal), and Orchestrator (background worker, no ingress). Infrastructure uses ACR for Docker images and deploys via Azure CLI.

A drugstore-specific highlight is the **replenishment score**: the system predicts when a customer needs to re-buy a product based on their purchase cycle and proactively suggests it at the right time.

---

## Tips for the Interview

### If they ask "Why Two-Tower instead of X?"
> "Two-Tower lets me pre-compute product embeddings offline and only compute the user embedding at serving time. This makes retrieval sub-5ms even with millions of products. A cross-network like DCN would give better accuracy but requires computing features for every user-item pair — too slow for retrieval."

### If they ask "How do you handle cold-start users?"
> "Users with no interaction history fall back to popularity-based recommendations. The system detects cold-start by checking the feature store — if no features exist for that user_id, it serves the trending products. As the user interacts, features get pushed via Feast's push source, and they gradually get personalized results."

### If they ask "How do you know the model is working in production?"
> "Three layers: First, the orchestrator computes recommendation quality metrics every 15 minutes — hit_rate@10, NDCG, coverage, diversity. Second, four statistical drift detectors run in parallel — chi-squared on category distributions, PSI on prediction scores, KS-test on ratings, and concept drift on conversion rates. When 2+ detectors fire simultaneously, the system automatically triggers retraining. Third, all metrics are logged to MLflow and visualized in Grafana dashboards in real-time, so I can see trends before they become critical."

### If they ask "What would you improve?"
> "Three things: First, I'd add a streaming feature pipeline with Kafka for real-time feature updates instead of batch simulation. Second, I'd implement the LightGBM re-ranking stage that's already scaffolded — it would improve NDCG significantly by using cross-features. Third, I'd add a proper CI/CD pipeline with canary deployment and the A/B testing module (also scaffolded) for safe model rollouts with statistical rigor."
