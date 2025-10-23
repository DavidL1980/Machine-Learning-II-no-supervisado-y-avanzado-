#====Filtrado colaborativo (Item-based, similitud coseno)
# Item-based collaborative filtering (pandas + sklearn)
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# supongamos df_ratings: columns = ['user_id','item_id','rating']
# ejemplo: carga desde CSV
df = pd.read_csv('ratings.csv')  

# construir matriz user-item (pivot)
R = df.pivot(index='user_id', columns='item_id', values='rating').fillna(0)

# matriz de similitud entre items (cosine)
item_sim = cosine_similarity(R.T)   # items x items
item_sim_df = pd.DataFrame(item_sim, index=R.columns, columns=R.columns)

def recommend_items_for_user(user_id, topn=10):
    user_ratings = R.loc[user_id]
    # score por item = suma(similarity * rating) / suma(similarity)
    scores = item_sim_df.dot(user_ratings) / (np.abs(item_sim_df).sum(axis=1) + 1e-9)
    # quitar items ya consumidos
    consumed = user_ratings[user_ratings > 0].index
    scores = scores.drop(index=consumed)
    return scores.sort_values(ascending=False).head(topn)

# Ejemplo
print(recommend_items_for_user(user_id=1, topn=10))


#============Matrix Factorization (SVD) con surprise — ratings explícitos
# pip install scikit-surprise
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate, train_test_split
import pandas as pd

# df con columnas userId, itemId, rating
df = pd.read_csv('ratings.csv')
reader = Reader(rating_scale=(df.rating.min(), df.rating.max()))
data = Dataset.load_from_df(df[['userId','itemId','rating']], reader)

# train/test split y ajustar SVD
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
algo = SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02)
algo.fit(trainset)

# evaluar con RMSE
from surprise import accuracy
predictions = algo.test(testset)
print("RMSE:", accuracy.rmse(predictions))

# recomendar top-N para un usuario
def top_n_recommendations(algo, user_id, all_item_ids, n=10):
    # predecir para items no vistos
    seen = set(df[df.userId==user_id].itemId)
    candidates = [iid for iid in all_item_ids if iid not in seen]
    preds = [(iid, algo.predict(user_id, iid).est) for iid in candidates]
    preds.sort(key=lambda x: x[1], reverse=True)
    return preds[:n]

all_items = df.itemId.unique()
print(top_n_recommendations(algo, user_id=1, all_item_ids=all_items, n=10))


#=========ALS para implicit feedback (librería implicit)
# pip install implicit
import scipy.sparse as sparse
import numpy as np
from implicit.als import AlternatingLeastSquares

# supongamos df_implicit tiene columnas: user_id, item_id, count (ej: clicks)
df = pd.read_csv('implicit_events.csv')  # user,item,interaction_count

# crear sparse matrix (items x users) que usa implicit
user_ids = df.user_id.astype('category')
item_ids = df.item_id.astype('category')
user_map = dict(enumerate(user_ids.cat.categories))
item_map = dict(enumerate(item_ids.cat.categories))

rows = df.item_id.cat.codes
cols = df.user_id.cat.codes
data = df['count'].astype(float)

# matriz item-user (implicit espera item x user)
item_user = sparse.coo_matrix((data, (rows, cols)))
item_user = item_user.tocsr()

# ajustar modelo ALS (factores latentes)
model = AlternatingLeastSquares(factors=50, regularization=0.01, iterations=20)
# opcional: aplicar weighting (confidence = 1 + alpha * count)
alpha = 40
confidence = (item_user * alpha).astype('double')
model.fit(confidence)

# recomendar para un usuario (user index u)
u = 0  # índice del usuario en user_id.cat.categories
recommended = model.recommend(u, item_user.T, N=10)  # devuelve (item_idx, score)
# mapear índices a item ids
recommended_items = [(item_ids.cat.categories[i], score) for i, score in recommended]
print(recommended_items)
