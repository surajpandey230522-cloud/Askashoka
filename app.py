# -------------------------------------------------
#  app.py  –  FIXED: No name conflict
# -------------------------------------------------
from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

app = Flask(__name__)
CORS(app)

# ------------------- 1. Load & embed the text -------------------
print("Loading ashoka_info.txt and building index...")

# 1. Read the file
with open('ashoka_info.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# 2. Split into chunks
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        if end >= len(text):
            break
    return chunks

chunks = chunk_text(text)

# 3. Embed
embedder = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = embedder.encode(chunks, show_progress_bar=False)
embeddings = np.array(embeddings).astype('float32')

# 4. Build FAISS index (FIXED NAME: faiss_index)
dimension = embeddings.shape[1]
faiss_index = faiss.IndexFlatL2(dimension)
faiss_index.add(embeddings)

print(f"Indexed {len(chunks)} chunks. Ready!")

# ------------------- 2. Retrieve context -------------------
def retrieve_context(query, k=3):
    q_vec = embedder.encode([query]).astype('float32')
    D, I = faiss_index.search(q_vec, k)  # ← Now using faiss_index
    context = "\n\n".join([chunks[i] for i in I[0]])
    return context

# ------------------- 3. Prompt -------------------
PROMPT = """
You are an AI assistant for Ashoka Institute of Technology and Management, Varanasi.
Answer ONLY using the context below. If unrelated, say:
"I can only help with Ashoka Institute information."

Context:
{context}

Question: {query}
Answer:
"""

# ------------------- 4. Routes -------------------
@app.route('/')
def index():
    with open('chatbot.html', 'r', encoding='utf-8') as f:
        return f.read()

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_msg = data.get('message', '').strip()
    if not user_msg:
        return jsonify({'response': 'Please type a question.'})

    # Retrieve
    context = retrieve_context(user_msg, k=3)

    # Generate
    full_prompt = PROMPT.format(context=context, query=user_msg)
    response = ollama.generate(model='llama3', prompt=full_prompt)
    answer = response['response'].strip()

    return jsonify({'response': answer})

# ------------------- 5. Run -------------------
if __name__ == '__main__':
    print("Server → http://localhost:5000")
    app.run(debug=True, port=5000)