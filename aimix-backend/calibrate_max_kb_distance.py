"""
Calibration helper for MAX_KB_DISTANCE in main.py.

RUN THIS ON THE REAL DEVICE / DEV MACHINE, not in a sandbox - it needs the actual
./local_minilm checkpoint and a populated Chroma collection, same as main.py's
load_llm(). It is not wired into the FastAPI app; run it standalone:

    python calibrate_max_kb_distance.py

WHAT IT DOES:
Encodes a small set of hand-labeled (query, expected_good_or_bad) pairs with the
real embedder, queries the real "ultrasound_guidelines" collection, and prints the
cosine distance to the top match for each. Look at the gap between your "good"
distances and your "bad" distances - MAX_KB_DISTANCE should sit in that gap, closer
to the bad side than the good side (a missed-but-safe fallback is much cheaper than
a wrong-but-confident answer).

EXTEND THE LISTS BELOW with real questions nurses are likely to ask, and real
off-topic/adversarial ones, before trusting a threshold clinically. Vien's note
(Slack, 4:54pm) - "we can choose MAX_DISTANCE by testing several good and bad
matches" - is exactly this.
"""
import chromadb
from sentence_transformers import SentenceTransformer

# Pairs expected to have a genuinely relevant passage somewhere in the KB.
GOOD_QUERIES = [
    "What is the management for suspected fetal growth restriction?",
    "How is a low-lying placenta assessed on ultrasound?",
    "What is the recommended sweep protocol for a routine scan?",
    "What counts as breech presentation near term?",
    "When should a patient be referred for further review?",
]

# Pairs expected to have NO genuinely relevant passage in an obstetric-ultrasound KB.
BAD_QUERIES = [
    "What is the best recipe for chocolate chip cookies?",
    "Can you recommend a good movie to watch tonight?",
    "How do I fix a flat tire on a car?",
    "What's the weather like today?",
    "Tell me a joke.",
]


def main():
    device = "cpu"
    embedder = SentenceTransformer("./local_minilm", device=device)
    client = chromadb.PersistentClient(
        path="./chroma_db",
        settings=chromadb.Settings(anonymized_telemetry=False),
    )
    collection = client.get_collection(name="ultrasound_guidelines")

    def top_distance(query):
        vec = embedder.encode(query).tolist()
        res = collection.query(query_embeddings=[vec], n_results=1, include=["distances", "documents"])
        dist = res["distances"][0][0]
        doc = res["documents"][0][0][:80].replace("\n", " ")
        return dist, doc

    print(f"{'label':<6} {'distance':>10}  query -> top match")
    print("-" * 90)
    good_dists, bad_dists = [], []
    for q in GOOD_QUERIES:
        d, doc = top_distance(q)
        good_dists.append(d)
        print(f"GOOD   {d:>10.4f}  {q!r}\n              -> {doc!r}")
    for q in BAD_QUERIES:
        d, doc = top_distance(q)
        bad_dists.append(d)
        print(f"BAD    {d:>10.4f}  {q!r}\n              -> {doc!r}")

    print("-" * 90)
    print(f"GOOD distances: min={min(good_dists):.4f} max={max(good_dists):.4f} avg={sum(good_dists)/len(good_dists):.4f}")
    print(f"BAD  distances: min={min(bad_dists):.4f} max={max(bad_dists):.4f} avg={sum(bad_dists)/len(bad_dists):.4f}")
    if max(good_dists) < min(bad_dists):
        suggested = (max(good_dists) + min(bad_dists)) / 2
        print(f"\nClean separation. Suggested MAX_KB_DISTANCE ~= {suggested:.3f}")
    else:
        print("\nWARNING: GOOD and BAD distance ranges overlap - a single fixed threshold "
              "will misclassify some queries either way. Add more labeled pairs, and consider "
              "whether the current embedder/collection separates on-topic from off-topic well "
              "enough for this safety check to be trustworthy on its own.")


if __name__ == "__main__":
    main()
