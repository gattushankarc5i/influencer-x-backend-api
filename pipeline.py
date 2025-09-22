# backend/pipeline.py
import os, json, pandas as pd, chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
import uvicorn


# ---- Setup ----
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_API_KEY = 'AIzaSyCWui4AgGFZtyknsGRjtB_8rWdgzaK_kyo' 
genai.configure(api_key=GOOGLE_API_KEY)

HF_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
DB_PATH = "./chroma_db"




app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # "*" allows all origins (for testing)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



def embed(texts):
    if isinstance(texts, str):
        texts = [texts]
    return HF_MODEL.encode(texts, convert_to_numpy=True).tolist()

def get_product_features(product_name, description=None, image_desc=None):
    if not (description or image_desc):
        raise ValueError("Provide either description or image_desc.")
    if description and image_desc:
        raise ValueError("Provide only one.")
    prompt = f"""
    You are an expert marketing analyst.
    Analyze the following product and return ONLY a valid JSON object:

    Product Name: "{product_name}"
    Product Description: "{description or image_desc}"

    JSON structure:
    {{
      "product_name": "{product_name}",
      "product_category": "...",
      "target_audience": {{
         "demographics": "...",
         "interests": [...],
         "pain_points": [...]
      }},
      "key_selling_points": [...],
      "emotional_and_functional_value": {{
         "functional_benefits": [...],
         "emotional_resonance": [...]
      }},
      "brand_vibe_and_tone": [...],
      "marketing_hooks": [...],
      "potential_marketing_angles": [...],
      "semantic_embedding_context": [...]
    }}
    """
    model = genai.GenerativeModel("gemini-2.5-flash")
    resp = model.generate_content(prompt)
    cleaned = resp.text.strip().replace("```json", "").replace("```", "")
    return json.loads(cleaned)

def query_influencers(product_features, thresholds):
    db = chromadb.PersistentClient(path=DB_PATH)
    coll = db.get_collection("influencers")

    # Build semantic query text
    fields = [
        "platform","location","languages","audience_interests",
        "niche_area","content_style","flexibility","controversies"
    ]
    product_text = "\n".join(f"{f}: {product_features.get(f, '')}" for f in fields)

    filters = {
        "$and":[
            {"follower_count":{"$gt":thresholds["follower_count"]}},
            {"avg_views_per_post":{"$gt":thresholds["avg_views_per_post"]}},
            {"engagement_rate":{"$gt":thresholds["engagement_rate"]}},
            {"cost_per_post":{"$lt":thresholds["cost_per_post"]}},
            {"roi":{"$gt":thresholds["roi"]}},
            {"authenticity":{"$gt":thresholds["authenticity"]}}
        ]
    }

    results = coll.query(
        query_texts=[product_text],
        n_results=50,
        where=filters
    )

    # Age filter
    age_range, min_prop = next(iter(thresholds["audience_distribution"].items()))
    filtered = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        try:
            dist = json.loads(meta["audience_distribution"].replace("'", '"'))
            if dist.get(age_range, 0) >= min_prop:
                filtered.append({"doc": doc, "meta": meta})
        except:
            continue
    return filtered[:5], product_text

def rerank_influencers(product_text, candidates):
    prompt = f"""
    You are an expert influencer marketing analyst.

    Product Details:
    {product_text}

    Potential Influencers:
    {json.dumps(candidates, indent=2)}

    Task:
    - Rerank and select the TOP 3 influencers.
    - For each, output ONLY a valid JSON array of 3 objects:
      [ {{
        "influencer_name": "...",
        "influencer_details": "...",
        "reason_for_fit": "...",
        "confidence_score": 0.xx
      }} ]
    """
    model = genai.GenerativeModel("gemini-2.5-flash")
    resp = model.generate_content(prompt)
    text = resp.text.strip().replace("```json","").replace("```","")
    return json.loads(text)

def run_pipeline(product_name, description, thresholds):
    product = get_product_features(product_name, description)
    matches, prod_text = query_influencers(product, thresholds)
    top3 = rerank_influencers(prod_text, matches)
    return {"product": product, "top_influencers": top3}




@app.post("/rank_influencers")
def rank(payload: dict):
    product_name = payload["product_name"]
    description  = payload["description"]
    thresholds   = payload.get("thresholds", {
        "follower_count":50000,
        "avg_views_per_post":1000,
        "engagement_rate":0.01,
        "audience_distribution":{"18-24":0.05},
        "cost_per_post":3000,
        "roi":1.0,
        "authenticity":0.2
    })
    return run_pipeline(product_name, description, thresholds)

# if __name__ == "__main__":
#     port = int(os.environ.get("PORT", 8000))  # fallback for local testing
#     uvicorn.run("pipeline:app", host="0.0.0.0", port=port)