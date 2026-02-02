import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_data(filepath):
    """
    Load data dari file CSV.
    """
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"❌ File not found at: {filepath}")
        raise

def handle_missing_values(df):
    """
    Mengisi missing values dengan Median (untuk numerik).
    Strategi ini dipilih karena data memiliki outlier, median lebih robust daripada mean.
    """
    print("   ... Imputing missing values with Median")
    
    # Hanya kolom numerik yang diisi median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    # Simpan median untuk laporan jika perlu
    fill_values = df[numeric_cols].median()
    
    # Isi data
    df[numeric_cols] = df[numeric_cols].fillna(fill_values)
    
    # Cek sisa missing value (jika ada kolom non-numerik)
    if df.isnull().sum().sum() > 0:
        print("   ⚠️ Note: Masih ada missing values di kolom kategori (akan diabaikan utk clustering).")
        
    return df

def cap_outliers(df, columns):
    """
    Menangani outlier dengan metode IQR Capping.
    Nilai di atas Upper Bound akan diturunkan ke Upper Bound.
    Nilai di bawah Lower Bound akan dinaikkan ke Lower Bound.
    """
    print("   ... Capping outliers (IQR Method)")
    df_capped = df.copy()
    
    for col in columns:
        Q1 = df_capped[col].quantile(0.25)
        Q3 = df_capped[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Lakukan capping
        df_capped[col] = np.where(df_capped[col] > upper_bound, upper_bound, df_capped[col])
        df_capped[col] = np.where(df_capped[col] < lower_bound, lower_bound, df_capped[col])
        
    return df_capped

def preprocess_pipeline(df):
    """
    Fungsi Utama Preprocessing sesuai PRD.
    1. Memisahkan fitur Clustering vs Profiling
    2. Cleaning & Outlier Handling
    3. Scaling
    """
    print("\n🚀 START PREPROCESSING")
    
    # 1. Definisi Fitur (Sesuai PRD Section 5.1)
    features_for_clustering = [
        # Engagement
        'Login_Frequency', 'Session_Duration_Avg', 'Pages_Per_Session', 
        'Mobile_App_Usage', 'Email_Open_Rate', 'Social_Media_Engagement_Score',
        # Transactional
        'Total_Purchases', 'Average_Order_Value', 'Lifetime_Value', 'Discount_Usage_Rate',
        # Recency & Lifecycle
        'Days_Since_Last_Purchase', 'Membership_Years',
        # Friction
        'Cart_Abandonment_Rate', 'Returns_Rate', 'Customer_Service_Calls'
    ]
    
    # 2. Imputasi Missing Values (ke seluruh data dulu agar data profil juga bersih)
    df_clean = handle_missing_values(df)
    
    # 3. Ambil data khusus clustering
    X = df_clean[features_for_clustering].copy()
    
    # 4. Outlier Handling (Hanya pada data clustering)
    X_capped = cap_outliers(X, features_for_clustering)
    
    # 5. Scaling (StandardScaler)
    print("   ... Scaling features (StandardScaler)")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_capped)
    
    # Jadikan dataframe lagi agar nama kolom tidak hilang
    X_scaled_df = pd.DataFrame(X_scaled, columns=features_for_clustering)
    
    print("✅ PREPROCESSING DONE")
    
    # Return: 
    # - df_clean: Data asli tapi bersih (untuk laporan/profiling)
    # - X_scaled_df: Data hasil olahan (untuk masuk ke K-Means)
    return df_clean, X_scaled_df