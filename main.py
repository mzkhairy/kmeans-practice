import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessing import load_data, preprocess_pipeline
from src.clustering import (
    find_optimal_k, run_kmeans, save_results,
    plot_categorized_bar_charts, plot_radar_chart, 
    plot_pca_scatter, plot_heatmap, plot_individual_cluster_details
)

def main():
    print("="*50)
    print("🤖 CUSTOMER SEGMENTATION PIPELINE (Final Run)")
    print("="*50)

    # --- CONFIG ---
    INPUT_FILE = 'data/raw/ecommerce_customer_churn_dataset.csv' 
    PROCESSED_DATA_FILE = 'data/processed/cleaned_customer_data.csv'
    OUTPUT_FILE = 'segmentation_results_with_clusters.csv'
    
    # --- LOAD & PREPROCESS ---
    try:
        df_raw = load_data(INPUT_FILE)
        df_clean, X_scaled = preprocess_pipeline(df_raw)
        
        os.makedirs('data/processed', exist_ok=True)
        df_clean.to_csv(PROCESSED_DATA_FILE, index=False)
        print(f"💾 Cleaned Data saved to: {PROCESSED_DATA_FILE}")
        
    except Exception as e:
        print(f"\n❌ CRITICAL ERROR: {e}")
        return

    # --- FIND OPTIMAL K (Elbow Method) ---
    # SEKARANG SUDAH DIAKTIFKAN KEMBALI
    find_optimal_k(X_scaled, max_k=8)

    # --- K-MEANS EXECUTION ---
    chosen_k = 4
    cluster_labels, kmeans_model = run_kmeans(X_scaled, n_clusters=chosen_k)

    # --- SAVE RESULTS ---
    df_final = save_results(df_clean, cluster_labels, output_filename=OUTPUT_FILE)

    # --- ADVANCED VISUALIZATION ---
    all_features = [
        'Login_Frequency', 'Session_Duration_Avg', 'Pages_Per_Session',
        'Mobile_App_Usage', 'Email_Open_Rate', 'Social_Media_Engagement_Score',
        'Total_Purchases', 'Average_Order_Value', 'Lifetime_Value', 'Discount_Usage_Rate',
        'Days_Since_Last_Purchase', 'Membership_Years',
        'Cart_Abandonment_Rate', 'Returns_Rate', 'Customer_Service_Calls'
    ]

    print("\n📊 GENERATING REPORTS...")
    
    plot_categorized_bar_charts(df_final)
    plot_radar_chart(df_final, all_features)
    plot_pca_scatter(X_scaled, cluster_labels + 1)
    plot_heatmap(df_final, all_features)
    plot_individual_cluster_details(df_final, all_features)

    print("\n✅ ALL PROCESSES FINISHED. Check 'outputs/reports/' folder.")

if __name__ == "__main__":
    main()