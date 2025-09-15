#!/usr/bin/env python
# coding: utf-8

# In[13]:


import os
import wikipedia
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI

client = OpenAI(api_key="")
EMBED_MODEL = "text-embedding-3-small"   # compact embedding model. 
LLM_MODEL = "gpt-3.5-turbo"              # 3.5

# -------- helpers --------
def chunk_text(text, chunk_size=800, overlap=100):
    chunks = [
    start = 0
    L = len(text)
    while start < L:
        end = min(start + chunk_size, L)
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]

def embed_text(text):
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return np.array(resp.data[0].embedding, dtype=np.float32)

# -------- build small KB from Wikipedia --------
titles = [
    "Python (programming language)"
]

docs = []
meta = []   # keep track of (title, chunk_index)
for t in titles:
    try:
        page = wikipedia.page(t)
        text = page.content
    except Exception:
        text = wikipedia.summary(t)  # fallback
    chunks = chunk_text(text, chunk_size=1000, overlap=200)
    for i, c in enumerate(chunks):
        docs.append(c)
        meta.append({"title": t, "chunk": i})

print(f"Loaded {len(docs)} chunks from {len(titles)} Wikipedia pages.")

# embed all chunks (small example: synchronous; for many docs batch the requests)
embeddings = np.vstack([embed_text(d) for d in docs])

# -------- query function --------
def maybe_retrieve(question, top_k=3, threshold=0.25):
    q_emb = embed_text(question)
    sims = cosine_similarity(q_emb.reshape(1, -1), embeddings).flatten()
    top_idx = sims.argsort()[-top_k:][::-1]

    if sims[top_idx[0]] < threshold:
        # No relevant context found
        return []
    
    return [{"score": float(sims[i]), "text": docs[i], "meta": meta[i]} for i in top_idx]


def answer_with_context(question, top_k=3):
    retrieved = maybe_retrieve(question, top_k=top_k)
    if not retrieved:
        # no context → just answer directly
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": question},
            ],
            temperature=0.7,
            max_tokens=300,
        )
        return resp.choices[0].message.content, []

    # ---- context branch ----
    context_blocks = []
    for i, r in enumerate(retrieved, start=1):
        context_blocks.append(f"[{i}] ({r['meta']['title']})\n{r['text']}")
    context = "\n\n---\n\n".join(context_blocks)

    system_msg = "You are a helpful assistant. Use only the provided context to answer. If the answer is not in the context, say you don't know."
    user_prompt = f"""Context (from Wikipedia):
{context}

Question: {question}

Answer concisely and cite the context block numbers you used (e.g. [1], [2])."""

    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=300,
    )
    return resp.choices[0].message.content, retrieved


if __name__ == "__main__":
    q = "How are you?"
    answer, retrieved = answer_with_context(q, top_k=3)
    print("=== Retrieved snippets (top 3) ===")
    for i,r in enumerate(retrieved,1):
        print(f"[{i}] title={r['meta']['title']} score={r['score']:.4f}")
        print(r['text'][:400].replace("\n", " "), "...\n")
    print("=== Model answer ===")
    print(answer)


# In[ ]:





# In[ ]:




