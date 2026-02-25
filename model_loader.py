import joblib
import pandas as pd

MODEL_PATH = "data/hybrid_recommender.pkl"
TRENDING_PATH = "data/trending_products.csv"
PRODUCTS_PATH = "data/products_df.csv"
INTERACTION_PATH = "data/interaction_df.csv"


def load_all():

    model = joblib.load(MODEL_PATH)

    trending_df = pd.read_csv(TRENDING_PATH)
    products_df = pd.read_csv(PRODUCTS_PATH)
    interaction_df = pd.read_csv(INTERACTION_PATH)

    return {
        "model": model,
        "trending": trending_df,
        "products": products_df,
        "interaction": interaction_df
    }
