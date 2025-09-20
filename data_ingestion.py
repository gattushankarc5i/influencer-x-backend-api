import os
import json
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

# ============================================================
# 1️⃣  Load & Clean CSV
# ============================================================
DATA_PATH = "data/influencers.csv"
CHROMA_PATH = "./chroma_db"   # <--- Loveble / pipeline.py will read from here
COLLECTION_NAME = "influencers"

df = pd.read_csv(DATA_PATH)

def clean_past_contracts(val):
    """Convert past_contracts to a JSON list or empty list."""
    if pd.isna(val) or val.strip() == "":
        return []
    try:
        return json.loads(val.replace("'", '"'))
    except Exception:
        return []

df["past_contracts"] = df["past_contracts"].apply(clean_past_contracts)

# ============================================================
# 2️⃣  Embedding Function (HuggingFace)
# ============================================================
class HFEmbeddingFunction:
    """Custom wrapper so Chroma can call SentenceTransformer directly."""
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def __call__(self, input):
        if isinstance(input, str):
            input = [input]
        emb = self.model.encode(input, show_progress_bar=False, convert_to_numpy=True)
        return emb.tolist()

    def name(self):
        return f"hf-{self.model_name}"

embedding_fn = HFEmbeddingFunction()

# ============================================================
# 3️⃣  Initialize Persistent Chroma
# ============================================================
os.makedirs(CHROMA_PATH, exist_ok=True)
client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_fn
)

# Optional: Clear collection before re-ingestion (avoid duplicates)
existing = collection.get()
if existing and len(existing["ids"]) > 0:
    collection.delete(ids=existing["ids"])
    print(f"🗑️  Cleared {len(existing['ids'])} old records from collection.")
else:
    print("ℹ️  Collection empty, nothing to delete.")


# ============================================================
# 4️⃣  Helper to Clean Metadata
# ============================================================
def clean_metadata(md: dict) -> dict:
    cleaned = {}
    for k, v in md.items():
        if isinstance(v, list):
            cleaned[k] = json.dumps(v)  # store lists as strings
        elif isinstance(v, (str, int, float, bool)) or v is None:
            cleaned[k] = v
        else:
            cleaned[k] = str(v)
    return cleaned

# ============================================================
# 5️⃣  Add Rows to Chroma
# ============================================================
semantic_fields = [
    "platform", "location", "languages", "audience_interests",
    "niche_area", "content_style", "flexibility", "controversies"
]

metadata_fields = [
    "follower_count", "avg_views_per_post", "engagement_rate",
    "audience_distribution", "cost_per_post", "past_contracts",
    "roi", "authenticity"
]

for _, row in df.iterrows():
    influencer_id = str(row["id"])
    name = row.get("name", "")

    # Build semantic text blob for embeddings
    text_blob = "\n".join(f"{f}: {row.get(f, '')}" for f in semantic_fields)

    # Numeric / categorical metadata
    metadata = {f: row.get(f, None) for f in metadata_fields}
    metadata.update({"id": influencer_id, "name": name})
    metadata = clean_metadata(metadata)

    collection.add(
        ids=[influencer_id],
        documents=[text_blob],
        metadatas=[metadata]
    )

print(f"✅ Loaded {len(df)} influencers into Chroma")
print(f"✅ Persistent DB saved at: {CHROMA_PATH}")

# ============================================================
# 6️⃣  Quick Test Query
# ============================================================
if __name__ == "__main__":
    query = "fitness influencer with at least 50k audience"
    results = collection.query(query_texts=[query], n_results=3)
    print("\n🔍 Sample Query Results:")
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(doc)
        print(meta)
        print("-" * 40)
