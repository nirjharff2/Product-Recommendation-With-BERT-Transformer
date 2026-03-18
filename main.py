import pandas as pd

df = pd.read_csv('data.csv')

def clean(row):
  title = row['title'] if pd.notna(row['title']) else ''
  brand = row['brand'] if pd.notna(row['brand']) else ''
  category = row['category'] if pd.notna(row['category']) else ''
  specs = ' '.join([f"{k}:{v}"for k,v in eval(row['specifications']).items()]) if pd.notna(row['specifications']) else ''
  return f"{title} {brand} {category} {specs}"

df['clean_text'] = df.apply(clean, axis=1)
df = df.dropna(subset=['clean_text'])


from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

df['embeddings'] = df['clean_text'].apply(lambda x: model.encode(x))

df.to_pickle('data.pkl')
df = pd.read_pickle('data.pkl')


from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def recom(q, top_k=5):
  qem = model.encode(q)
  df['similiarity'] = df['embeddings'].apply(lambda x: cosine_similarity([qem], [x]).flatten()[0])
  recomm = df.sort_values('similiarity', ascending=False).head(top_k)
  return recomm[['title', 'brand', 'category', 'imgs' ,'similiarity']]



qq = "samsung galaxy"
rr = recom(qq)
rr
