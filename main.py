from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from model_loader import load_all
from recommender import *

app = FastAPI(title="Hybrid Recommendation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

data = load_all()


@app.get("/")
def home():
    return {"status": "Hybrid Recommender Running"}


# -----------------------------
# TRENDING
# -----------------------------
@app.get("/trending")
def trending(n: int = Query(10, ge=1, le=100)):
    df = get_trending(data, n)
    return df.to_dict(orient="records")


# -----------------------------
# SIMILAR PRODUCTS
# -----------------------------
@app.get("/recommend/similar")
def similar(product_id: int, n: int = 5):
    df = get_similar_products(data, product_id, n)
    if df is None:
        return {"error": "product not found"}
    return df.to_dict(orient="records")


# -----------------------------
# USER RECOMMENDATIONS
# -----------------------------
@app.get("/recommend/user")
def user(customer_id: int, n: int = 5):
    df = get_user_recommendations(data, customer_id, n)
    if df is None:
        return {"error": "user not found"}
    return df.to_dict(orient="records")
