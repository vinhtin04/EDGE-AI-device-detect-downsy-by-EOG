import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
import os

# ================= CẤU HÌNH =================
INPUT_FILE = "vinh_1.csv"
OUTPUT_FILE = "eog_data_label.csv"
FS = 150 # Tần số lấy mẫu (Hz)

# Kích thước cửa sổ phân tích (mỗi hàng ngang sẽ có 125 mẫu tín hiệu)
CHUNK_SIZE = 125 
STEP_SIZE = 125   

# Cấu hình bộ lọc
LOWCUT = 0.0007
HIGHCUT = 10
ORDER = 4

# Cấu hình ngưỡng thích nghi
ALPHA = 0.0008
K = 2.5
MIN_SLOPE = 1

# ================= HÀM XỬ LÝ 1 CHUNK =================
def get_label_for_chunk(chunk_signal, sos):
    chunk_signal = np.squeeze(chunk_signal)
    N = len(chunk_signal)
    
    if N <= 27:
        return "flat"

    chunk_signal = chunk_signal * 10e6

    # 1. Lọc dải thông và Loại bỏ thành phần DC
    filtered = sosfiltfilt(sos, chunk_signal)
    filtered -= np.mean(filtered)

    # 2. Tính đạo hàm
    diff_signal = np.diff(filtered, prepend=filtered[0])

    # 3. Ngưỡng thích nghi & Phát hiện sự kiện
    mean_ema = 0
    std_ema = np.std(diff_signal) if np.std(diff_signal) > 0 else 1.0
    
    adaptive_threshold = np.zeros_like(diff_signal)
    adaptive_threshold_neg = np.zeros_like(diff_signal)
    
    events = []  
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
            if diff_signal[i] > adaptive_threshold[i]:
                future = diff_signal[i : min(i + 10, N)]
                if len(future) > 0 and np.mean(future) > MIN_SLOPE:
                    events.append("up")
                    cooldown = 15 
            
            elif diff_signal[i] < adaptive_threshold_neg[i]:
                future = diff_signal[i : min(i + 10, N)]
                if len(future) > 0 and np.mean(future) < -MIN_SLOPE:
                    events.append("down")
                    cooldown = 15 

    # --- 4. PHÂN LOẠI VÀ GÁN NHÃN ---
    score = 0
    for e in events:
        if e == 'up': score += 1
        elif e == 'down': score -= 1
    
    if score > 0:
        return "rising"
    elif score < 0:
        return "falling"
    else:
        if not events:
            return "flat"
        first_event = events[0]
        last_event = events[-1]
        if first_event == 'down' and last_event == 'up':
            return "rising"
        else:
            return "flat"

# ================= HÀM CHÍNH (MAIN) =================
def main():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Không tìm thấy file đầu vào: {INPUT_FILE}")
        return

    print("⏳ Đang đọc dữ liệu từ file CSV...")
    df = pd.read_csv(INPUT_FILE, header=None)
    raw_data = df.select_dtypes(include=[np.number]).values.flatten()
    print(f"📊 Tổng số mẫu đọc được: {len(raw_data)}")
    
    if len(raw_data) < CHUNK_SIZE:
        print("❌ Dữ liệu quá ngắn!")
        return

    # Bộ lọc Butterworth
    nyquist = 0.5 * FS
    low = LOWCUT / nyquist
    high = HIGHCUT / nyquist
    sos = butter(N=ORDER, Wn=[low, high], btype='band', output='sos')

    # Danh sách chứa toàn bộ dữ liệu hàng ngang để lưu file
    final_rows = []
    
    # Phục vụ cho việc vẽ đồ thị
    chunk_indices = []
    labels = []

    print("🚀 Đang cắt tín hiệu thành hàng ngang và phân loại...")
    for start_idx in range(0, len(raw_data) - CHUNK_SIZE + 1, STEP_SIZE):
        end_idx = start_idx + CHUNK_SIZE
        chunk = raw_data[start_idx:end_idx]
        
        # Gán nhãn
        label = get_label_for_chunk(chunk, sos)
        
        labels.append(label)
        chunk_indices.append((start_idx, end_idx))
        
        # GỘP CHUỖI SỐ VÀ NHÃN: Tạo thành một hàng ngang gồm 125 giá trị số + 1 chữ nhãn ở cuối
        current_row = list(chunk) + [label]
        final_rows.append(current_row)

    # --- PHẦN VẼ ĐỒ THỊ TRỰC QUAN HÓA ---
    print("🎨 Đang tạo đồ thị...")
    plt.figure(figsize=(15, 6))
    plt.plot(raw_data, color='black', alpha=0.4, label='Tín hiệu EOG gốc', linewidth=1)
    
    rising_x, rising_y = [], []
    falling_x, falling_y = [], []
    flat_x, flat_y = [], []
    
    for idx, (start_idx, end_idx) in enumerate(chunk_indices):
        label = labels[idx]
        x_indices = np.arange(start_idx, end_idx)
        y_values = raw_data[start_idx:end_idx]
        
        if label == "rising":
            rising_x.extend(x_indices)
            rising_y.extend(y_values)
        elif label == "falling":
            falling_x.extend(x_indices)
            falling_y.extend(y_values)
        else:
            flat_x.extend(x_indices)
            flat_y.extend(y_values)

    if flat_x:
        plt.scatter(flat_x, flat_y, color='gray', s=3, alpha=0.3, label='Flat')
    if rising_x:
        plt.scatter(rising_x, rising_y, color='green', s=6, label='Rising (Xanh)')
    if falling_x:
        plt.scatter(falling_x, falling_y, color='red', s=6, label='Falling (Đỏ)')

    plt.title("Trực quan hóa nhãn Tín hiệu EOG", fontsize=14, fontweight='bold')
    plt.xlabel("Samples", fontsize=12)
    plt.ylabel("Amplitude", fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    print("📊 Đang hiển thị đồ thị...")
    plt.tight_layout()
    
    # --- PHẦN XUẤT FILE CSV THEO HÀNG NGANG ---
    # Tạo DataFrame từ mảng final_rows đã gộp ở trên
    df_out = pd.DataFrame(final_rows)
    
    # Xuất file hoàn toàn không chứa tiêu đề (header=False) và không chứa số thứ tự dòng (index=False)
    df_out.to_csv(OUTPUT_FILE, index=False, header=False)
    print(f"💾 Đã ghi đè file thành công! Kết quả lưu tại: {OUTPUT_FILE}")
    print("--- THỐNG KÊ SỐ LƯỢNG NHÃN ---")
    print(df_out.iloc[:, -1].value_counts())

    plt.show()

if __name__ == "__main__":
    main()