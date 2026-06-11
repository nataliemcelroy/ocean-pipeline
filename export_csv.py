"""
export_csv.py — convert profiles5.json (build5.py output) into a flat CSV.

Reads:  data/profiles5.json
Writes: ocean_scores.csv

Columns:
  uid, n_books, avg_rating, pca_x, pca_y,
  v4_O, v4_C, v4_E, v4_A, v4_N,
  bert_O, bert_C, bert_E, bert_A, bert_N,
  ens_O, ens_C, ens_E, ens_A, ens_N,
  v4_std_O..N, top_titles, sample_review
"""
import json, csv, os, sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/profiles5.json"
DST = sys.argv[2] if len(sys.argv) > 2 else "ocean_scores.csv"
TR  = ["O", "C", "E", "A", "N"]

D = json.load(open(SRC))
users = D["users"]

cols = ["uid", "n_books", "avg_rating", "pca_x", "pca_y"]
for p in ("v4", "bert", "ens"):
    cols += [f"{p}_{t}" for t in TR]
cols += [f"v4_std_{t}" for t in TR]
cols += ["top_titles", "sample_review"]

with open(DST, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for u in users:
        row = [
            u["uid"],
            u.get("n", 0),
            round(float(u.get("avg_rating", 0.0)), 3),
            round(float(u["xy"][0]), 4),
            round(float(u["xy"][1]), 4),
        ]
        for t in TR: row.append(round(float(u["v4_ocean"][t]), 2))
        for t in TR: row.append(round(float(u["bert_ocean"][t]), 2))
        for t in TR: row.append(round(float(u["ocean"][t]), 2))
        for t in TR: row.append(round(float(u.get("v4_std", {}).get(t, 0.0)), 2))
        titles = " | ".join((u.get("top_titles") or [])[:10])
        review = (u.get("sample_review") or "").replace("\n", " ").strip()[:400]
        row.append(titles)
        row.append(review)
        w.writerow(row)

print(f"wrote {DST} with {len(users)} rows and {len(cols)} columns")
