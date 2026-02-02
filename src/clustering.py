import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
from math import pi

# Konfigurasi Output Folder
REPORT_DIR = "outputs/reports"
MODEL_DIR = "outputs/models"
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# --- DEFINISI KATEGORI FITUR ---
FEATURE_CATEGORIES = {
    "Engagement": [
        'Login_Frequency', 'Session_Duration_Avg', 'Pages_Per_Session',
        'Mobile_App_Usage', 'Email_Open_Rate', 'Social_Media_Engagement_Score'
    ],
    "Transactional": [
        'Total_Purchases', 'Average_Order_Value', 'Lifetime_Value', 'Discount_Usage_Rate'
    ],
    "Recency_Lifecycle": [
        'Days_Since_Last_Purchase', 'Membership_Years'
    ],
    "Friction": [
        'Cart_Abandonment_Rate', 'Returns_Rate', 'Customer_Service_Calls'
    ]
}

def find_optimal_k(X_scaled_df, max_k=10):
    """Mencari K optimal dengan Elbow & Silhouette."""
    print("\n🔍 FINDING OPTIMAL K (Elbow Method)")
    inertia = []
    silhouette_scores = []
    K_range = range(2, max_k + 1)
    
    # Sampling jika data terlalu besar
    X_sample = X_scaled_df.sample(n=min(10000, len(X_scaled_df)), random_state=42)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled_df)
        inertia.append(kmeans.inertia_)
        score = silhouette_score(X_sample, kmeans.predict(X_sample))
        silhouette_scores.append(score)
        print(f"       K={k}: Silhouette={score:.4f}")

    # Plotting Improvement
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot Inertia (Elbow)
    color = 'tab:red'
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('Inertia (Sum of Squared Distances)', color=color)
    ax1.plot(K_range, inertia, 'o-', color=color, label='Inertia')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, alpha=0.3) # Tambah grid biar rapi

    # Plot Silhouette
    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('Silhouette Score', color=color)  
    ax2.plot(K_range, silhouette_scores, 's--', color=color, label='Silhouette')
    ax2.tick_params(axis='y', labelcolor=color)

    # Tambahkan Garis Penanda di K=4 (Rekomendasi Kita)
    plt.axvline(x=4, color='black', linestyle='--', alpha=0.7, label='Selected K=4')

    plt.title('Evaluation: Elbow Method & Silhouette Score')
    fig.tight_layout()
    plt.savefig(f"{REPORT_DIR}/1_elbow_silhouette_plot.png")
    plt.close()
    print("✅ Elbow Plot saved.")

def run_kmeans(X_scaled_df, n_clusters=4):
    """Menjalankan K-Means & Save Model."""
    print(f"\n⚙️ RUNNING K-MEANS (K={n_clusters})")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled_df)
    
    joblib.dump(kmeans, f"{MODEL_DIR}/kmeans_model_k{n_clusters}.pkl")
    return cluster_labels, kmeans

# ==========================================
# BAGIAN VISUALISASI KOMPLEKS
# ==========================================

def plot_categorized_bar_charts(df_final):
    """1. Membuat Bar Chart terpisah per Kategori."""
    print("   ... Generating Categorized Bar Charts")
    
    # numeric_only=True agar tidak error pada kolom string
    df_mean = df_final.groupby('Cluster_Label').mean(numeric_only=True)
    
    for category_name, features in FEATURE_CATEGORIES.items():
        valid_features = [f for f in features if f in df_mean.columns]
        if not valid_features: continue
        
        df_subset = df_mean[valid_features].reset_index()
        df_melted = df_subset.melt(id_vars='Cluster_Label', var_name='Feature', value_name='Average Value')
        df_melted['Cluster_Label'] = df_melted['Cluster_Label'].astype(str)

        plt.figure(figsize=(12, 6))
        ax = sns.barplot(data=df_melted, x='Feature', y='Average Value', hue='Cluster_Label', palette='viridis')
        
        for container in ax.containers:
            ax.bar_label(container, fmt='%.1f', padding=3, fontsize=9)

        plt.title(f'Cluster Comparison: {category_name}', fontsize=14)
        plt.xticks(rotation=15)
        plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(f"{REPORT_DIR}/2_barchart_{category_name}.png")
        plt.close()

def plot_radar_chart(df_final, features):
    """2. Membuat Radar Chart (Spider Plot)."""
    print("   ... Generating Radar Chart")
    
    scaler = MinMaxScaler()
    df_grouped = df_final.groupby('Cluster_Label')[features].mean()
    df_scaled = pd.DataFrame(scaler.fit_transform(df_grouped), columns=features, index=df_grouped.index)
    
    categories = list(df_scaled.columns)
    N = len(categories)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1] 

    plt.figure(figsize=(12, 12))
    ax = plt.subplot(111, polar=True)
    
    plt.xticks(angles[:-1], categories, size=8)
    ax.set_rlabel_position(0)
    plt.yticks([0.25, 0.5, 0.75], ["0.25", "0.5", "0.75"], color="grey", size=7)
    plt.ylim(0, 1)

    palette = sns.color_palette("viridis", n_colors=len(df_scaled))
    
    for i, (idx, row) in enumerate(df_scaled.iterrows()):
        values = row.tolist()
        values += values[:1]
        cluster_name = f"Cluster {idx}"
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=cluster_name, color=palette[i])
        ax.fill(angles, values, color=palette[i], alpha=0.1)

    plt.title('Cluster Personas (Normalized 0-1)', size=16, y=1.1)
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/3_radar_chart.png")
    plt.close()

def plot_pca_scatter(X_scaled, cluster_labels):
    """3. PCA Scatter Plot."""
    print("   ... Generating PCA Scatter Plot")
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(X_scaled)
    
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=pca_result[:,0], y=pca_result[:,1], hue=cluster_labels, palette='viridis', s=50, alpha=0.6)
    plt.title('Cluster Visualization using PCA (2D Projection)')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.legend(title='Cluster')
    plt.savefig(f"{REPORT_DIR}/4_pca_scatter.png")
    plt.close()

def plot_heatmap(df_final, features):
    """4. Heatmap."""
    print("   ... Generating Heatmap")
    cluster_means = df_final.groupby('Cluster_Label')[features].mean()
    scaler = MinMaxScaler() 
    cluster_means_scaled = pd.DataFrame(scaler.fit_transform(cluster_means), 
                                        columns=features, index=cluster_means.index)

    plt.figure(figsize=(12, 8))
    sns.heatmap(cluster_means_scaled, annot=True, cmap="YlGnBu", fmt=".2f", linewidths=.5)
    plt.title('Feature Intensity Heatmap (Normalized per Feature)')
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/5_heatmap.png")
    plt.close()

def plot_individual_cluster_details(df_final, features):
    """5. Detail per Cluster (Deviation)."""
    print("   ... Generating Individual Cluster Insights")
    
    global_mean = df_final[features].mean()
    cluster_means = df_final.groupby('Cluster_Label')[features].mean()
    deviation = ((cluster_means - global_mean) / global_mean) * 100
    
    for cluster_id in deviation.index:
        plt.figure(figsize=(10, 8))
        row = deviation.loc[cluster_id].sort_values(ascending=True)
        colors = ['red' if x < 0 else 'green' for x in row]
        row.plot(kind='barh', color=colors)
        plt.axvline(x=0, color='black', linestyle='--')
        plt.title(f'Cluster {cluster_id} Profile: Deviation from Global Average (%)')
        plt.xlabel('% Difference from Average User')
        plt.tight_layout()
        plt.savefig(f"{REPORT_DIR}/6_detail_cluster_{cluster_id}.png")
        plt.close()

def save_results(df_original, cluster_labels, output_filename="segmentation_results.csv"):
    df_final = df_original.copy()
    df_final['Cluster_Label'] = cluster_labels + 1
    path = f"outputs/{output_filename}"
    df_final.to_csv(path, index=False)
    print(f"💾 Results saved to: {path}")
    return df_final