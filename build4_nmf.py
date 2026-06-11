"""Sophisticated OCEAN classifier: TF-IDF over raw shelves + NMF latent topics
+ anchor-based trait projection + richer text features + bootstrap uncertainty.
"""
import gzip, json, math, re, collections, time, os, glob, random, sys
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import NMF, PCA

random.seed(13); np.random.seed(13)

BIG = "goodreads_interactions_dedup.json"
TARGET_USERS = 500
MIN_RATED = 25
MAX_RATED = 600
N_COMPONENTS = 24
BOOTSTRAP = 25

BOOK_FILES = sorted(glob.glob("data/*_books_young_adult.json"))
print("Book files:", [os.path.basename(f) for f in BOOK_FILES])

# =================== PASS 1: shelf vocabulary ===================
BEHAVIORAL = re.compile(
    r"^(to-read|currently-reading|default|owned|favou?rites?|read|read-\d|"
    r"audio|audiobook|audio-book|ebook|e-book|kindle|library|wish|"
    r"books-i-own|my-books|own|owned-books|to-buy|tbr|have-read|next|later|"
    r"\d{4}|maybe|re-read|reread|did-not-finish|dnf|abandoned|hardcover|paperback|"
    r"book-club|giveaway|signed|first-editions?|unread|bought|reviewed|gifts?)$"
)
def keep_shelf(name):
    n = name.lower().strip()
    if len(n) < 3 or len(n) > 40: return False
    if BEHAVIORAL.match(n): return False
    if not re.search(r"[a-z]", n): return False
    return True

print("\n[Pass 1] Building shelf vocabulary...")
t0=time.time()
shelf_total = collections.Counter()
for bf in BOOK_FILES:
    n0=0
    with open(bf,"rt") as f:
        for line in f:
            d = json.loads(line); n0+=1
            for s in d.get("popular_shelves",[]):
                name = s.get("name","").lower()
                c = int(s.get("count",0))
                if c >= 3 and keep_shelf(name):
                    shelf_total[name] += c
    print(f"  {os.path.basename(bf)}: {n0} books (cumulative vocab: {len(shelf_total)})")

VOCAB_SIZE = 2500
vocab = [w for w,_ in shelf_total.most_common(VOCAB_SIZE)]
vocab_idx = {w:i for i,w in enumerate(vocab)}
print(f"  final vocab: {len(vocab)}   top-10: {vocab[:10]}")
print(f"  pass1 time: {time.time()-t0:.0f}s")

# =================== PASS 2: stream 73GB -> pick users ===================
print(f"\n[Pass 2] Streaming 73GB file, selecting {TARGET_USERS} users...")
t0=time.time()
selected = []             # list[(uid, [(bid,rating,text)])]
cur_uid = None
cur_recs = []
bytes_read = 0; lines = 0
size = os.path.getsize(BIG)

def eval_user(uid, recs):
    rated = [r for r in recs if r[1] >= 1]
    if not (MIN_RATED <= len(rated) <= MAX_RATED): return
    selected.append((uid, rated))

with open(BIG, "rb") as f:
    for raw in f:
        lines += 1; bytes_read += len(raw)
        try: d = json.loads(raw)
        except: continue
        uid = d["user_id"]
        if uid != cur_uid:
            if cur_uid is not None:
                eval_user(cur_uid, cur_recs)
                if len(selected) >= TARGET_USERS: break
            cur_uid = uid; cur_recs = []
        r = d.get("rating") or 0
        if r >= 1:
            cur_recs.append((d["book_id"], r, d.get("review_text_incomplete","") or ""))
        if lines % 2_000_000 == 0:
            print(f"  {lines/1e6:.1f}M lines | {bytes_read/1e9:.1f}GB ({bytes_read/size*100:.0f}%) | selected={len(selected)} | {time.time()-t0:.0f}s")

print(f"  selected {len(selected)} users from {lines/1e6:.1f}M lines, {bytes_read/1e9:.1f}GB, {time.time()-t0:.0f}s")

needed_books = set()
for uid, recs in selected:
    for bid,_,_ in recs: needed_books.add(bid)
print(f"  distinct books needed: {len(needed_books)}")

# =================== PASS 3: book -> shelf vector (only needed books) ===================
print(f"\n[Pass 3] Building shelf vectors for needed books...")
t0=time.time()
book_titles = {}
book_vec = {}  # bid -> list[(idx,count)]
for bf in BOOK_FILES:
    with open(bf,"rt") as f:
        for line in f:
            d = json.loads(line)
            bid = d.get("book_id")
            if bid not in needed_books or bid in book_vec: continue
            book_titles[bid] = (d.get("title") or "").strip()
            v = []
            for s in d.get("popular_shelves",[]):
                name = s.get("name","").lower()
                if name in vocab_idx:
                    v.append((vocab_idx[name], int(s.get("count",0))))
            book_vec[bid] = v
print(f"  matched {len(book_vec)}/{len(needed_books)} books in {time.time()-t0:.0f}s")

# Drop users with too few known-topic books
keep = []
for uid, recs in selected:
    known = sum(1 for bid,_,_ in recs if bid in book_vec and book_vec[bid])
    if known >= 8:
        keep.append((uid, recs))
selected = keep
print(f"  kept {len(selected)} users with ≥8 known-topic books")

# =================== Build user-shelf sparse matrix ===================
print(f"\n[TF-IDF + NMF] Building user-shelf matrix...")
rows, cols, data = [], [], []
for i,(uid,recs) in enumerate(selected):
    agg = collections.Counter()
    for bid, r, _ in recs:
        bv = book_vec.get(bid)
        if not bv: continue
        w = r/5.0
        for idx, c in bv:
            agg[idx] += c*w
    for idx, v in agg.items():
        rows.append(i); cols.append(idx); data.append(v)
X = sparse.csr_matrix((data,(rows,cols)), shape=(len(selected), len(vocab)), dtype=np.float64)
print(f"  X shape {X.shape}, nnz {X.nnz}")

tfidf = TfidfTransformer(sublinear_tf=True)
Xt = tfidf.fit_transform(X)
# Float precision can introduce tiny negatives; clip.
Xt.data = np.maximum(Xt.data, 0.0)
print(f"  TF-IDF done")

nmf = NMF(n_components=N_COMPONENTS, init="nndsvd", max_iter=400, random_state=7)
W = nmf.fit_transform(Xt)      # (n_users, k)
H = nmf.components_            # (k, vocab)
print(f"  NMF W={W.shape} H={H.shape}, reconstruction err={nmf.reconstruction_err_:.2f}")

# Describe each latent component by its top shelves
print("\n  Latent topics:")
for k in range(N_COMPONENTS):
    top = np.argsort(-H[k])[:6]
    print(f"   T{k:02d}: " + ", ".join(vocab[j] for j in top))

# =================== Anchor projection ===================
ANCHORS = {
    "O": ["literary-fiction","classics","philosophy","poetry","art","science-fiction","dystopia","magical-realism","existentialism","modernism","postmodern","world-literature","translated","experimental","surrealism","essays","literary"],
    "C": ["self-help","productivity","business","history","biography","nonfiction","non-fiction","science","finance","management","education","health","reference","leadership","economics","politics","memoir"],
    "E": ["romance","chick-lit","humor","humour","contemporary","young-adult","beach-read","fun","romantic-comedy","chick-lit","womens-fiction","light","popular"],
    "A": ["romance","religion","christian","inspirational","spirituality","family","parenting","clean","sweet","heartwarming","comfort","feel-good","friendship","faith"],
    "N": ["horror","gothic","dark","psychological","thriller","tragedy","grief","mental-health","war","suspense","noir","post-apocalyptic","crime","mystery","dark-fantasy"],
}
def anchor_vec(tags):
    v = np.zeros(len(vocab), dtype=np.float32)
    for t in tags:
        if t in vocab_idx: v[vocab_idx[t]] = 1.0
    return v
A_raw = np.stack([anchor_vec(ANCHORS[t]) for t in "OCEAN"]).astype(np.float64)
A_tf = tfidf.transform(sparse.csr_matrix(A_raw))
A_tf.data = np.maximum(A_tf.data, 0.0)
A_lat = nmf.transform(A_tf)  # (5, k)
print(f"\n  Anchor latent vectors: {A_lat.shape}")

def cos(a,B):
    an = np.linalg.norm(a) + 1e-9
    Bn = np.linalg.norm(B, axis=1) + 1e-9
    return (B @ a) / (Bn * an)

topic_scores = np.zeros((len(selected), 5), dtype=np.float32)
for ti in range(5):
    topic_scores[:,ti] = cos(A_lat[ti], W)
print("  Topic sim (O range):", topic_scores[:,0].min(), topic_scores[:,0].max())

# =================== Bootstrap uncertainty over bookshelf ===================
print("\n[Bootstrap] Estimating per-user topic-score stddev...")
boot_std = np.zeros_like(topic_scores)
for ui,(uid,recs) in enumerate(selected):
    known = [(bid, r) for bid,r,_ in recs if book_vec.get(bid)]
    if len(known) < 5: continue
    bs_scores = []
    for _ in range(BOOTSTRAP):
        idxs = np.random.randint(0, len(known), size=len(known))
        agg = collections.Counter()
        for i in idxs:
            bid, r = known[i]
            for j,c in book_vec[bid]:
                agg[j] += c*(r/5.0)
        row = np.zeros(len(vocab), dtype=np.float64)
        for j,v in agg.items(): row[j] = v
        row_tf = tfidf.transform(sparse.csr_matrix(row))
        row_tf.data = np.maximum(row_tf.data, 0.0)
        row_lat = nmf.transform(row_tf)[0]
        bs_scores.append([float(cos(A_lat[t], row_lat.reshape(1,-1))[0]) for t in range(5)])
    bs = np.array(bs_scores)
    boot_std[ui] = bs.std(0)
    if ui % 100 == 0: print(f"  bootstrap user {ui}/{len(selected)}")
print(f"  mean bootstrap std per trait: {boot_std.mean(0)}")

# =================== Richer text features ===================
POS={"love","beautiful","amazing","wonderful","brilliant","favorite","stunning","perfect","delight","joy","hope","heart","gentle","kind","sweet","lovely","excellent","great","enjoyed","inspiring","moving","touching","best","fantastic","adored","enchanting"}
NEG={"hate","boring","terrible","awful","bad","worst","dull","disappointing","pretentious","tedious","annoying","weak","hated","dislike","waste","stupid","ridiculous"}
ANX={"anxiety","fear","sad","dark","death","lonely","pain","grief","cry","wept","broken","lost","hurt","suffer","despair","depression","anxious","afraid","scared","haunting","traumatic"}
INTEL={"metaphor","allegory","symbolism","prose","imagery","narrative","thematic","allusion","rhetoric","existential","aesthetic","profound","nuanced","evocative","philosophical","intricate","complex","structure","voice","unreliable"}
SOCIAL={"we","us","together","friend","family","community","share","shared","gift","recommend","everyone","people","friends","book-club"}
FIRSTP={"i","me","my","mine","myself","i'm","i've","i'll","i'd"}
WORD = re.compile(r"[A-Za-z']+")
SENT = re.compile(r"[.!?]+")

def textfeats(texts):
    tokens = []
    for t in texts:
        if t: tokens += [w.lower() for w in WORD.findall(t)]
    joined = " ".join(texts)
    n = len(tokens)
    if n == 0:
        return np.zeros(12, dtype=np.float32)
    S = set(tokens)
    sents = max(1, len([s for s in SENT.split(joined) if s.strip()]))
    avg_wl = np.mean([len(w) for w in tokens]) if tokens else 0
    feats = np.array([
        math.log1p(n),                                     # log length
        len(S)/n,                                          # TTR
        sum(1 for w in tokens if w in POS)/n,
        sum(1 for w in tokens if w in NEG)/n,
        sum(1 for w in tokens if w in ANX)/n,
        sum(1 for w in tokens if w in INTEL)/n,
        sum(1 for w in tokens if w in SOCIAL)/n,
        sum(1 for w in tokens if w in FIRSTP)/n,
        joined.count("!")/max(1,len(joined)/100),
        joined.count("?")/max(1,len(joined)/100),
        avg_wl,
        n / sents,                                         # avg sentence length
    ], dtype=np.float32)
    return feats

TF_NAMES = ["len","ttr","pos","neg","anx","intel","social","firstp","excl","qmark","avgwl","avgsl"]
text_mat = np.stack([textfeats([t for _,_,t in recs]) for _,recs in selected])
# z-score
tf_mean = text_mat.mean(0); tf_sd = text_mat.std(0) + 1e-9
text_z = (text_mat - tf_mean) / tf_sd
print(f"\n  Text feature matrix: {text_mat.shape}")

# Signed text weights
TW = {
  "O": {"intel":+1.4,"ttr":+1.1,"avgwl":+0.6,"len":+0.5,"avgsl":+0.4},
  "C": {"len":+0.9,"ttr":+0.5,"intel":+0.4,"avgsl":+0.4,"excl":-0.6,"firstp":-0.2},
  "E": {"excl":+1.2,"social":+1.0,"pos":+0.6,"len":+0.3},
  "A": {"pos":+1.2,"social":+0.9,"neg":-0.9,"anx":-0.4,"firstp":-0.2},
  "N": {"anx":+1.5,"neg":+1.0,"pos":-0.6,"firstp":+0.4,"qmark":+0.3},
}
def idx(name): return TF_NAMES.index(name)
text_scores = np.zeros((len(selected),5), dtype=np.float32)
for ti,t in enumerate("OCEAN"):
    s = np.zeros(len(selected), dtype=np.float32)
    for k,w in TW[t].items(): s += text_z[:,idx(k)] * w
    text_scores[:,ti] = s

# =================== Combine & final normalize ===================
# Standardize topic sims across cohort first
ts_z = (topic_scores - topic_scores.mean(0)) / (topic_scores.std(0)+1e-9)
raw = 0.65*ts_z + 0.35*text_scores          # both components are now z-ish

# Sigmoid-map to 0..100 per trait
def sigmap(x):
    z = (x - x.mean(0)) / (x.std(0)+1e-9)
    return 100/(1+np.exp(-z))

final = sigmap(raw)
# Bootstrap CI: propagate boot_std through the topic->raw->sigmoid chain (approx)
# derivative of sigmoid(z) wrt topic_sim ≈ 0.65/sd_ts * final*(1-final)/100
final_std = np.zeros_like(final)
for ti in range(5):
    sd_ts = topic_scores[:,ti].std()+1e-9
    deriv = 0.65/sd_ts * final[:,ti]*(100-final[:,ti])/100
    final_std[:,ti] = np.abs(deriv) * boot_std[:,ti]

# =================== Latent-space map (PCA of W) ===================
pca = PCA(n_components=2, random_state=3).fit(W)
XY = pca.transform(W)

# =================== Assemble output ===================
users_out = []
for i,(uid,recs) in enumerate(selected):
    ratings = [r for _,r,_ in recs if r]
    titles = sorted([(r, book_titles.get(bid,"")) for bid,r,_ in recs if book_titles.get(bid)], reverse=True)
    sample = next((t for _,_,t in recs if t and 40 < len(t) < 260), "")
    ocean = {t: round(float(final[i,ti]),1) for ti,t in enumerate("OCEAN")}
    ocean_ci = {t: round(float(final_std[i,ti]),1) for ti,t in enumerate("OCEAN")}
    users_out.append({
        "uid": uid[:8],
        "n": len(recs),
        "avg_rating": round(float(np.mean(ratings)),2) if ratings else 0,
        "ocean": ocean,
        "ocean_std": ocean_ci,
        "topic_sim": {t: round(float(topic_scores[i,ti]),3) for ti,t in enumerate("OCEAN")},
        "text_z":   {k: round(float(text_z[i,idx(k)]),2) for k in ["intel","ttr","pos","neg","anx","social","excl"]},
        "xy": [round(float(XY[i,0]),3), round(float(XY[i,1]),3)],
        "top_titles": [t for _,t in titles[:6]],
        "sample_review": sample,
    })

out = {
    "users": users_out,
    "n_users": len(users_out),
    "n_components": N_COMPONENTS,
    "vocab_size": len(vocab),
    "topics": [[vocab[j] for j in np.argsort(-H[k])[:6]] for k in range(N_COMPONENTS)],
    "bootstrap": BOOTSTRAP,
}
json.dump(out, open("data/profiles4.json","w"))
print(f"\nWrote profiles4 for {len(users_out)} users")
print(f"Mean |Δ| per trait from bootstrap: {final_std.mean(0).round(1)}")
