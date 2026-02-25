# -----------------------------
# TRENDING
# -----------------------------
def get_trending(data, n=10):
    
    trending = data["trending"].copy()
    products = data["products"]

    result = trending.merge(products, on="product_id")

    cols = [
        "product_id",
        "product_name",
        "product_brand",
        "product_category",
        "avg_rating",
        "total_orders",
        "total_trending_score"
    ]

    return result[cols].sort_values(
        "total_trending_score", ascending=False
    ).head(n)
# -----------------------------
# SIMILAR PRODUCTS
# -----------------------------
def get_similar_products(data, product_id, n):

    model = data["model"]
    sim_df = model["product_similarity_df"]
    products = data["products"]

    if product_id not in sim_df.index:
        return None

    scores = sim_df.loc[product_id].sort_values(ascending=False)
    scores = scores.drop(product_id, errors="ignore")

    top_ids = scores.head(n).index.tolist()

    return products[products["product_id"].isin(top_ids)]


# -----------------------------
# USER RECOMMENDATIONS
# -----------------------------
def get_user_recommendations(data, customer_id, n):
    
    model = data["model"]
    svd = model["svd_model"]
    matrix = model["user_item_matrix"]
    products = data["products"]

    # fallback if user not in training data
    if customer_id not in matrix.index:
        print("User not found, returning trending products.")
        return get_trending(data, n)

    purchased = matrix.loc[customer_id]
    purchased = purchased[purchased > 0].index.tolist()

    preds = []

    for pid in matrix.columns:

        if pid in purchased:
            continue

        score = svd.predict(customer_id, pid).est
        preds.append((pid, score))

    preds.sort(key=lambda x: x[1], reverse=True)

    top_ids = [p[0] for p in preds[:n]]

    return products[products["product_id"].isin(top_ids)]