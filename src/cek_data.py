import pandas as pd

file_path = 'data/raw/ecommerce_customer_churn_dataset.csv'

try:
    # Load data
    df = pd.read_csv(file_path)
    
    print("="*40)
    print("LAPORAN KESEHATAN DATA")
    print("="*40)
    print(f"Total Baris Data : {df.shape[0]}")
    print(f"Total Kolom      : {df.shape[1]}")
    print("-" * 40)
    
    # Cek missing values
    missing = df.isnull().sum()
    
    # Filter hanya kolom yang punya missing value
    missing = missing[missing > 0]
    
    if missing.empty:
        print("\n✅ BERITA BAGUS: Tidak ada data kosong (NULL/NaN) sama sekali!")
        print("Kita bisa langsung lanjut ke tahap Scaling.")
    else:
        print(f"\n⚠️ DITEMUKAN {len(missing)} KOLOM DENGAN DATA KOSONG:\n")
        print(f"{'Nama Kolom':<30} | {'Jumlah Kosong':<15} | {'Persentase'}")
        print("-" * 65)
        for col, count in missing.items():
            percentage = (count / df.shape[0]) * 100
            print(f"{col:<30} | {count:<15} | {percentage:.2f}%")
            
    print("\n" + "="*40)

except FileNotFoundError:
    print("❌ Error: File CSV tidak ditemukan. Pastikan nama file benar.")
except Exception as e:
    print(f"❌ Terjadi kesalahan: {e}")