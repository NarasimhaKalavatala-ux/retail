import pandas as pd
import numpy as np
import joblib
from surprise import Dataset, Reader, SVD
from sklearn.metrics.pairwise import cosine_similarity

# Paths
INTERACTION_PATH = "data/interaction_df.csv"
PRODUCTS_PATH = "data/products_df.csv"
MODEL_PATH = "data/hybrid_recommender.pkl"

# ----------------------------
# 1) Load data
# ----------------------------
interaction_df = pd.read_csv(INTERACTION_PATH)
products_df = pd.read_csv(PRODUCTS_PATH)
interaction_df = interaction_df.dropna() 
print(interaction_df.columns)
# Required columns in interaction_df:
# customer_id, product_id, interaction_score

# ----------------------------
# 2) Build user-item matrix
# ----------------------------
top_products = interaction_df["product_id"].value_counts().head(5000).index
top_users = interaction_df["customer_id"].value_counts().head(10000).index

filtered_df = interaction_df[
    interaction_df["customer_id"].isin(top_users) &
    interaction_df["product_id"].isin(top_products)
]

user_item_matrix = filtered_df.pivot_table(
    index="customer_id",
    columns="product_id",
    values="interaction_score",
    fill_value=0
)

# ----------------------------
# 3) Train Surprise SVD
# ----------------------------
reader = Reader(
    rating_scale=(
        filtered_df["interaction_score"].min(),
        filtered_df["interaction_score"].max()
    )
)



data = Dataset.load_from_df(
    filtered_df[["customer_id", "product_id", "interaction_score"]],
    reader
)

trainset = data.build_full_trainset()

svd_model = SVD(n_factors=50, random_state=42)
svd_model.fit(trainset)

# ----------------------------
# 4) Build product similarity df
# (item-item similarity from matrix)
# ----------------------------
item_matrix = user_item_matrix.T  # items x users

sim_matrix = cosine_similarity(item_matrix)

product_similarity_df = pd.DataFrame(
    sim_matrix,
    index=item_matrix.index,
    columns=item_matrix.index
)

# ----------------------------
# 5) Save everything in ONE pickle
# ----------------------------
joblib.dump({
    "svd_model": svd_model,
    "user_item_matrix": user_item_matrix,
    "product_similarity_df": product_similarity_df
}, MODEL_PATH)

print("✅ Saved hybrid_recommender.pkl with all required keys!")
print("Keys saved: svd_model, user_item_matrix, product_similarity_df")


print("Total products in similarity matrix:", len(product_similarity_df))
print(product_similarity_df.index[:20])
