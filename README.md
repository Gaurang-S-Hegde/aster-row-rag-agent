# Aster & Row Reliable RAG Support Agent

## Overview

Aster & Row is a fictional e-commerce company that sells bags,
drinkware, and travel accessories.

This project implements a reliable customer-support agent that
answers customer questions using a controlled knowledge base and
mock order data.

The system is designed to reduce common RAG problems such as:

- Using outdated policies
- Using internal documents as customer-facing information
- Returning private customer information
- Choosing unreliable sources
- Following malicious instructions inside retrieved documents
- Guessing when information is unavailable
- Mishandling conflicting policies

---

## Architecture

```text
Customer
   |
   v
Support Agent
   |
   +----------------------+
   |                      |
   v                      v
Order Questions       Policy Questions
   |                      |
   v                      v
orders.json               RAG
                          |
                          v
                  Document Loading
                          |
                          v
                       Chunking
                          |
                          v
                 Sentence Embeddings
                          |
                          v
                       FAISS
                          |
                          v
                    Vector Search
                          |
                          v
                       Reranking
                          |
                 +--------+--------+
                 |        |        |
                 v        v        v
             Authority  Safety  Conflict
               Score    Check   Detection
                 |        |        |
                 +--------+--------+
                          |
                          v
                       Mock LLM
                          |
                          v
                  Customer Answer