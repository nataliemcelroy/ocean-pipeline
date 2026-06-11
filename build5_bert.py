"""v5: transformer-based OCEAN classifier.

Uses fastembed (ONNX BGE-small, 384-d) to embed each reader's bookshelf
document and five OCEAN anchor descriptions, then scores by cosine similarity.
Ensembles with the v4 TF-IDF+NMF topic signal for a final score.
"""
import json, math, numpy as np
from fastembed import TextEmbedding
from sklearn.decomposition import PCA

np.random.seed(19)

D = json.load(open("data/profiles4.json"))
users = D["users"]
TR = list("OCEAN")

# ---------- Build reader documents ----------
def reader_doc(u):
    titles = ". ".join((u.get("top_titles") or [])[:15])
    review = (u.get("sample_review") or "").strip()
    # the document is: a list of the books this reader loves, plus their own words
    return f"This reader's favorite books include: {titles}. In their own words: {review}"

docs = [reader_doc(u) for u in users]
print(f"Built {len(docs)} reader documents. Example:\n  {docs[0][:260]}...")

# ---------- OCEAN anchor descriptions ----------
# Each trait is described with several sentences derived from Big Five
# personality psychology. The model embeds the *semantic meaning* of the
# trait, not hand-picked shelf tags.
ANCHORS = {
  "O": [
    "A reader with high openness to experience is intellectually curious, imaginative, and drawn to abstract ideas, philosophy, literary fiction, poetry, experimental writing, unusual perspectives, classics, art, and speculative science fiction that challenges conventions.",
    "This reader enjoys symbolism, metaphor, unreliable narrators, translated literature, and books that prioritize ideas and aesthetics over plot. They are open to ambiguity and moral complexity.",
  ],
  "C": [
    "A highly conscientious reader is disciplined, organized, and purposeful in their reading. They gravitate toward nonfiction, history, biography, science, self-improvement, business, productivity, and practical guides that help them learn, plan, and achieve goals.",
    "They prefer well-structured books, factual accuracy, and long-form narratives that reward patient, methodical attention.",
  ],
  "E": [
    "An extraverted reader is warm, sociable, enthusiastic, and drawn to fast-paced, upbeat, entertaining books. They enjoy contemporary romance, humor, romantic comedy, chick-lit, beach reads, feel-good fiction, young adult novels, and popular page-turners they can share with friends.",
    "They write reviews that are lively, exclamatory, and full of social references like recommendations to family and book clubs.",
  ],
  "A": [
    "An agreeable reader is warm, compassionate, and values kindness, cooperation, and harmony. They prefer heartwarming family stories, inspirational memoirs, clean romance, Christian fiction, gentle middle-grade books, and uplifting narratives about friendship and faith.",
    "Their reviews tend to be positive, generous, and focused on emotional connection rather than criticism.",
  ],
  "N": [
    "A reader high in neuroticism is emotionally sensitive and drawn to dark, anxious, ruminative, and intense stories. They favor gothic horror, psychological thrillers, tragic literary fiction, war and grief memoirs, post-apocalyptic dystopia, and books that explore depression, fear, loss, and suffering.",
    "Their reviews often carry emotional intensity, anxious language, and self-focused first-person reflection.",
  ],
}

# ---------- Embed (small BGE model ~130MB) ----------
print("\nLoading embedding model (first run downloads ~130MB)...")
model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
print("Model ready. Embedding documents...")

user_emb = np.array(list(model.embed(docs)), dtype=np.float32)
print(f"  user embeddings: {user_emb.shape}")

anchor_emb = {}
for t, sents in ANCHORS.items():
    vecs = np.array(list(model.embed(sents)), dtype=np.float32)
    v = vecs.mean(0)
    anchor_emb[t] = v / (np.linalg.norm(v)+1e-9)
A = np.stack([anchor_emb[t] for t in TR])
print(f"  anchor embeddings: {A.shape}")

# ---------- Cosine sim → raw trait scores ----------
Un = user_emb / (np.linalg.norm(user_emb, axis=1, keepdims=True)+1e-9)
sim = Un @ A.T            # (n_users, 5)
print(f"  sim matrix: {sim.shape}, sample row (user 0): {sim[0].round(3)}")

# ---------- Normalize per-trait and blend with v4 topic signal ----------
def zsig(x):
    z = (x - x.mean(0)) / (x.std(0)+1e-9)
    return 100/(1+np.exp(-z))

bert_final = zsig(sim)

# Pull v4 topic_sim (cosine in NMF latent space)
v4_topic = np.array([[u["topic_sim"][t] for t in TR] for u in users])
v4_final = zsig(v4_topic)

# Ensemble 60/40 BERT/v4 (BERT is the main signal, v4 topic adds structure)
ensemble = 0.6*bert_final + 0.4*v4_final

# ---------- PCA of embeddings for visualization ----------
pca = PCA(n_components=2, random_state=1).fit(user_emb)
XY = pca.transform(user_emb)

# ---------- Assemble output ----------
out_users = []
for i,u in enumerate(users):
    out_users.append({
        "uid": u["uid"],
        "n": u["n"],
        "avg_rating": u["avg_rating"],
        "top_titles": u["top_titles"][:6],
        "sample_review": u["sample_review"],
        "bert_sim":  {t: round(float(sim[i,ti]),3) for ti,t in enumerate(TR)},
        "bert_ocean":{t: round(float(bert_final[i,ti]),1) for ti,t in enumerate(TR)},
        "v4_ocean":  {t: u["ocean"][t] for t in TR},
        "v4_std":    {t: u["ocean_std"][t] for t in TR},
        "ocean":     {t: round(float(ensemble[i,ti]),1) for ti,t in enumerate(TR)},
        "xy":        [round(float(XY[i,0]),3), round(float(XY[i,1]),3)],
    })

# Agreement metric between v4 and BERT
corr = np.zeros(5)
for ti in range(5):
    a = v4_final[:,ti]; b = bert_final[:,ti]
    corr[ti] = float(np.corrcoef(a,b)[0,1])
print(f"\nPearson correlation between v4 and BERT scores per trait:")
for t,c in zip(TR, corr): print(f"  {t}: {c:+.3f}")

json.dump({
    "users": out_users,
    "model": "BAAI/bge-small-en-v1.5",
    "dim": int(user_emb.shape[1]),
    "agreement": {t: round(float(c),3) for t,c in zip(TR, corr)},
}, open("data/profiles5.json","w"))
print(f"\nWrote profiles5 for {len(out_users)} users.")
