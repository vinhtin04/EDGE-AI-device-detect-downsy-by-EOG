import pandas as pd
import numpy as np
from scipy.signal import butter, sosfiltfilt
import os

# ================= CẤU HÌNH =================
INPUT_FILE = "eog_data_scaled.csv"
OUTPUT_FILE = "eog_data_label.csv"
FS = 125  # Tần số lấy mẫu

# Cấu hình bộ lọc
LOWCUT = 0.0007
HIGHCUT = 10
ORDER = 4

# Cấu hình ngưỡng
ALPHA = 0.0008
K = 2.5
MIN_SLOPE = 1

# ================= HÀM XỬ LÝ 1 CHUNK (LOGIC MỚI) =================
def get_label_for_chunk(chunk_signal, sos):
    """
    Logic cập nhật:
    1. Score > 0 -> Rising
    2. Score < 0 -> Falling
    3. Score == 0 (Số lần lên = Số lần xuống):
       - Nếu Xuống trước -> Lên sau (Down...Up): RISING (Yêu cầu đặc biệt)
       - Nếu Lên trước -> Xuống sau (Up...Down): FLAT (Nháy mắt)
    """
    N = len(chunk_signal)
    chunk_signal = chunk_signal * 10e6

    # 1. Lọc và DC Removal
    filtered = sosfiltfilt(sos, chunk_signal)
    filtered -= np.mean(filtered)

    # 2. Đạo hàm
    diff_signal = np.diff(filtered, prepend=filtered[0])

    # 3. Ngưỡng thích nghi & Phát hiện sự kiện
    mean_ema = 0
    std_ema = np.std(diff_signal) if np.std(diff_signal) > 0 else 1.0
    
    adaptive_threshold = np.zeros_like(diff_signal)
    adaptive_threshold_neg = np.zeros_like(diff_signal)
    
    events = [] # Lưu danh sách thứ tự: ['up', 'down', 'up', ...]
    cooldown = 0 

    for i in range(N):
        mean_ema = (1 - ALPHA) * mean_ema + ALPHA * diff_signal[i]
        std_ema = (1 - ALPHA) * std_ema + ALPHA * abs(diff_signal[i] - mean_ema)
        
        adaptive_threshold[i] = mean_ema + K * std_ema + 2
        adaptive_threshold_neg[i] = -mean_ema - K * std_ema - 1
        
        if cooldown > 0:
            cooldown -= 1
            continue

        if i > 0:
            # Check LÊN
            if diff_signal[i] > adaptive_threshold[i]:
                future = diff_signal[i : min(i + 10, N)]
                if len(future) > 0 and np.mean(future) > MIN_SLOPE:
                    events.append("up")
                    cooldown = 15 
            
            # Check XUỐNG
            elif diff_signal[i] < adaptive_threshold_neg[i]:
                future = diff_signal[i : min(i + 10, N)]
                if len(future) > 0 and np.mean(future) < -MIN_SLOPE:
                    events.append("down")
                    cooldown = 15 

    # --- 4. PHÂN LOẠI NHÃN (QUAN TRỌNG) ---
    # Tính điểm ròng
    score = 0
    for e in events:
        if e == 'up': score += 1
        elif e == 'down': score -= 1
    
    # Trường hợp 1: Rõ ràng là Lên hoặc Xuống
    if score > 0:
        return "rising"
    elif score < 0:
        return "falling"
    
    # Trường hợp 2: Score = 0 (Lên bằng Xuống)
    else:
        if not events:
            return "flat" # Không có sự kiện nào
        
        # Kiểm tra thứ tự sự kiện đầu và cuối
        first_event = events[0]
        last_event = events[-1]
        
        # Logic đặc biệt của bạn:
        # Nếu bắt đầu là 'down' và kết thúc là 'up' -> Coi là Rising
        if first_event == 'down' and last_event == 'up':
            return "rising"
        
        # Ngược lại: Bắt đầu 'up' kết thúc 'down' -> Nháy mắt -> Flat
        else:
            return "flat"

# ================= MAIN =================
def main():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Không tìm thấy file: {INPUT_FILE}")
        return

    print("⏳ Đang đọc file CSV...")
    df = pd.read_csv(INPUT_FILE, header=None)
    data_values = df.select_dtypes(include=[np.number]).values
    print(f"📊 Data shape: {data_values.shape}")
    
    # Bộ lọc
    nyquist = 0.5 * FS
    low = LOWCUT / nyquist
    high = HIGHCUT / nyquist
    sos = butter(N=ORDER, Wn=[low, high], btype='band', output='sos')

    labels = []
    print("🚀 Running logic...")
    
    for i in range(len(data_values)):
        chunk = data_values[i]
        label = get_label_for_chunk(chunk, sos)
        labels.append(label)
        
        if i % 1000 == 0 and i > 0:
            print(f"   Processed {i} chunks...")

    # Lưu kết quả
    df_out = pd.DataFrame(data_values)
    df_out["label"] = labels
    
    # Lưu file không header (cho model training) hoặc có header (để xem)
    # Ở đây tôi để header=False để giống format cũ
    df_out.to_csv(OUTPUT_FILE, index=False, header=False)
    
    print("\n✅ Xong!")
    print(f"💾 File: {OUTPUT_FILE}")
    print("--- Thống kê ---")
    print(pd.Series(labels).value_counts())

if __name__ == "__main__":
    main()