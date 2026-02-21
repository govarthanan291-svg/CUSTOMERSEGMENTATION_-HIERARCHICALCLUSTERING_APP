import pandas as pd, numpy as np, pickle, warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score

df = pd.read_csv('CC_GENERAL.csv')
cust_ids = df['CUST_ID'].values
df_model = df.drop(columns=['CUST_ID'])

imputer = SimpleImputer(strategy='median')
X_imp = pd.DataFrame(imputer.fit_transform(df_model), columns=df_model.columns)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imp)

# Find optimal K
inertias, sil_scores = [], []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

best_k = list(K_range)[np.argmax(sil_scores)]
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)
df['CLUSTER'] = labels

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
df['PCA1'] = X_pca[:,0]; df['PCA2'] = X_pca[:,1]

with open('cc_kmeans.pkl','wb') as f:   pickle.dump(kmeans, f)
with open('cc_scaler.pkl','wb') as f:   pickle.dump(scaler, f)
with open('cc_imputer.pkl','wb') as f:  pickle.dump(imputer, f)
with open('cc_pca.pkl','wb') as f:      pickle.dump(pca, f)

key_cols = ['BALANCE','PURCHASES','CASH_ADVANCE','CREDIT_LIMIT','PAYMENTS','PURCHASES_FREQUENCY','PRC_FULL_PAYMENT','TENURE']
artifacts = {
    'best_k': int(best_k), 'feature_cols': list(df_model.columns),
    'inertias': inertias, 'sil_scores': sil_scores, 'k_range': list(K_range),
    'pca_var': pca.explained_variance_ratio_.tolist(),
    'cluster_sizes': df['CLUSTER'].value_counts().sort_index().to_dict(),
    'cluster_means': df.groupby('CLUSTER')[key_cols].mean().round(2).to_dict(),
    'silhouette_final': float(silhouette_score(X_scaled, labels)),
    'cluster_names': {0:"💳 Active Transactors",1:"😐 Moderate Users",2:"💵 Cash Advancers"},
    'cluster_colors': {0:"#8b5cf6",1:"#06b6d4",2:"#f59e0b"},
    'cluster_strategies': {
        0:"Target with premium rewards, travel miles, and higher credit limits.",
        1:"Boost engagement with personalised offers and instalment campaigns.",
        2:"Proactive risk management: balance transfer offers and financial counselling."
    },
}
with open('cc_artifacts.pkl','wb') as f: pickle.dump(artifacts, f)
df.to_csv('cc_clustered.csv', index=False)
print(f"✅ Done! K={best_k}, Silhouette={artifacts['silhouette_final']:.4f}")
