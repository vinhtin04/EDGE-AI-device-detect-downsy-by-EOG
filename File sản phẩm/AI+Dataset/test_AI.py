# ===============================================
# TEST CNN1D - PHÂN LOẠI rising / flat / falling
# ===============================================

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
# ====== BƯỚC 1: ĐỌC DỮ LIỆU CSV ======
file_path = "windowed_labeled_blink.csv"  # ⚠️ file test (đã chia đoạn)

def plot_three_cases(X_proc, y_true, label_classes):
    # Thiết lập kích thước chữ chung (Global font sizes)
    TITLE_SIZE = 22
    SUBTITLE_SIZE = 18
    LABEL_SIZE = 15
    TICK_SIZE = 12

    indices = []
    for label_name in ['flat', 'rising', 'falling']:
        label_idx = np.where(label_classes == label_name)[0][0]
        match_idx = np.where(y_true == label_idx)[0]
        if len(match_idx) > 0:
            indices.append(match_idx[0])

    if len(indices) < 3: return

    fig, axes = plt.subplots(2, 3, figsize=(20, 12), sharex=True)
    
    titles = ['Flat', 'Rising', 'Falling']
    colors = ['#7f8c8d', '#27ae60', '#e74c3c'] 

    for i, idx in enumerate(indices):
        ch1_signal = X_proc[idx, :, 0]
        ch2_diff = X_proc[idx, :, 1]
        
        # --- HÀNG 1: KÊNH 1 ---
        axes[0, i].plot(ch1_signal, color=colors[i], lw=3) # Tăng độ dày đường vẽ (lw)
        axes[0, i].set_title(titles[i], fontsize=SUBTITLE_SIZE, fontweight='bold', pad=15)
        
        if i == 0: 
            axes[0, i].set_ylabel("Signal", fontsize=LABEL_SIZE, fontweight='bold')
        
        # Tăng kích thước số trên trục (Ticks)
        axes[0, i].tick_params(axis='both', labelsize=TICK_SIZE)
        axes[0, i].grid(True, alpha=0.3)
        
        # --- HÀNG 2: KÊNH 2 ---
        axes[1, i].plot(ch2_diff, color='purple', lw=2, linestyle='--')
        
        if i == 0: 
            axes[1, i].set_ylabel("Channel 2:\nDerivative", fontsize=LABEL_SIZE, fontweight='bold')
        
        axes[1, i].set_xlabel("Timesteps", fontsize=LABEL_SIZE, fontweight='bold')
        
        # Tăng kích thước số trên trục (Ticks)
        axes[1, i].tick_params(axis='both', labelsize=TICK_SIZE)
        axes[1, i].grid(True, alpha=0.3)
        axes[1, i].axhline(0, color='black', lw=1, alpha=0.5)

    # Tiêu đề tổng lớn hơn
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    plt.show()

try:
    df = pd.read_csv(file_path,header=None, encoding="utf-8-sig")
except UnicodeDecodeError:
    df = pd.read_csv(file_path,header=None, encoding="latin1")

print("📋 Kích thước DataFrame:", df.shape)
print(df.head())

# X: tất cả cột trừ cột cuối | y: cột cuối là nhãn
X_raw = df.iloc[:, :-1].astype(np.float32).values
y_str = df.iloc[:, -1].astype(str).values

Fs = 150  # Hz
lowcut, highcut = 0.0007, 10
Wn = [lowcut / (Fs / 2), highcut / (Fs / 2)]
sos = butter(N=4, Wn=Wn, btype='band', output='sos')

# Áp dụng bộ lọc cho từng đoạn (từng hàng)
X_filtered_list = []
for segment in X_raw:
    filtered_segment = sosfiltfilt(sos, segment)
    filtered_segment -= np.mean(filtered_segment) # Centering
    X_filtered_list.append(filtered_segment)

X = np.array(X_filtered_list, dtype=np.float32)

print(f"\n✅ Đã áp dụng lọc thông dải cho {len(X)} đoạn.")

# ====== BƯỚC 2: TẢI LABEL & MAPPING ======
label_classes = np.load("label_classes.npy")
label_map = {name: i for i, name in enumerate(label_classes)}
y = pd.Series(y_str).map(label_map).fillna(0).astype(np.int32).values

num_classes = len(label_classes)
y_onehot = tf.keras.utils.to_categorical(y, num_classes)

print("\n📊 Phân bố lớp:")
unique, counts = np.unique(y, return_counts=True)
for lbl, cnt in zip(unique, counts):
    print(f"  {label_classes[lbl]}: {cnt} mẫu")

# ====== BƯỚC 3: TIỀN XỬ LÝ (giống lúc train) ======
X = (X - np.mean(X, axis=1, keepdims=True)) / (np.std(X, axis=1, keepdims=True) + 1e-8)
diffs = np.diff(X, prepend=X[:, 0:1], axis=1)
X_proc = np.stack([X, diffs], axis=-1)

print(f"\n✅ Dữ liệu test: {X_proc.shape}")

# 🧾 === KIỂM TRA DỮ LIỆU MẪU THỨ 2 ===
row_index = 1  # dòng thứ 2 trong file CSV
print("\n📄 Dữ liệu GỐC dòng 2:")
print(df.iloc[row_index, :-1].values)

print("\n⚙️ Dữ liệu SAU CHUẨN HÓA (đưa vào model):")
print(X[row_index])

print("\n🔹 Input thật của model (sau khi thêm kênh đạo hàm):")
print(X_proc[row_index])
print("Hình dạng:", X_proc[row_index].shape)

# ====== BƯỚC 4: TẢI MÔ HÌNH ======
print("\n📦 Đang tải mô hình đã huấn luyện...")
model = load_model("cnn1d_signal_classifier_stable.h5")
model.summary()

# ====== BƯỚC 5: DỰ ĐOÁN ======
print("\n🚀 Đang dự đoán...")
y_pred_prob = model.predict(X_proc)
y_pred_raw = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_onehot, axis=1)
"""
# ====== BƯỚC 6: HẬU XỬ LÝ (Adaptive Threshold) ======
diff_signal_all = X_proc[:, :, 1].mean(axis=1)

alpha = 0.0008
k = 2.5
mean_ema = 0
std_ema = np.std(diff_signal_all[:10])
adaptive_threshold = np.zeros_like(diff_signal_all)
adaptive_threshold_neg = np.zeros_like(diff_signal_all)

for i in range(len(diff_signal_all)):
    mean_ema = (1 - alpha) * mean_ema + alpha * diff_signal_all[i]
    std_ema = (1 - alpha) * std_ema + alpha * abs(diff_signal_all[i] - mean_ema)
    adaptive_threshold[i] = mean_ema + k * std_ema
    adaptive_threshold_neg[i] = -mean_ema - k * std_ema

# Dùng ngưỡng xác suất để hiệu chỉnh
threshold_prob = 0.6
y_pred = []

for i, prob in enumerate(y_pred_prob):
    max_prob = np.max(prob)
    label_idx = np.argmax(prob)
    diff_val = diff_signal_all[i]

    if max_prob < threshold_prob:
        if diff_val > adaptive_threshold[i]:
            label_idx = np.where(label_classes == 'rising')[0][0]
        elif diff_val < adaptive_threshold_neg[i]:
            label_idx = np.where(label_classes == 'falling')[0][0]
        else:
            label_idx = np.where(label_classes == 'flat')[0][0]
    y_pred.append(label_idx)

y_pred = np.array(y_pred)
"""
y_pred = y_pred_raw
# ====== BƯỚC 7: ĐÁNH GIÁ ======
print("\n=== 🧠 KẾT QUẢ PHÂN LOẠI ===")
print(classification_report(y_true, y_pred, target_names=label_classes))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix (Test)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.colorbar()
plt.show()

# ====== BƯỚC 8: VẼ KIỂM TRA NGẪU NHIÊN ======
sample_idx = np.random.randint(0, len(X_proc))
signal = X_proc[sample_idx, :, 0]
diff_signal = X_proc[sample_idx, :, 1]
pred_probs = y_pred_prob[sample_idx]
pred_label = label_classes[np.argmax(pred_probs)]
true_label = label_classes[np.argmax(y_onehot[sample_idx])]

plt.figure(figsize=(14, 8))

plt.subplot(3, 1, 1)
plt.plot(signal, color='blue')
plt.title(f"Tín hiệu (True: {true_label}, Pred: {pred_label})")
plt.ylabel("Amplitude")
#plt.grid(True)

plt.subplot(3, 1, 2)
plt.plot(diff_signal, color='purple', label="Đạo hàm")
#plt.axhline(adaptive_threshold.mean(), color='orange', linestyle='--', label='+Ngưỡng TB')
#plt.axhline(adaptive_threshold_neg.mean(), color='cyan', linestyle='--', label='-Ngưỡng TB')
plt.legend()
plt.title("Ngưỡng thích nghi (Adaptive Threshold)")
#plt.grid(True)

plt.subplot(3, 1, 3)
plt.bar(label_classes, pred_probs, color=['gray', 'red', 'green'])
plt.axhline(y=0.6, color='orange', linestyle='--', label='Threshold 0.6')
plt.ylim([0, 1])
plt.title("Xác suất dự đoán")
plt.ylabel("Probability")
plt.legend()
plt.tight_layout()
plt.show()

print("\n✅ Đã hoàn thành test mô hình CNN1D!")
# ====== BƯỚC 9: IN OUTPUT CỦA TỪNG LAYER ======
print("\n🔍 In đầu ra của từng layer cho mẫu thứ 2...\n")

# Lấy sample thứ 2 (index = 1)
sample_input = X_proc[df.index[1]:df.index[1]+1]  # giữ nguyên dạng (1, length, channels)
print(sample_input)
# Tạo model trung gian: input → tất cả các layer output
layer_outputs = [layer.output for layer in model.layers]
intermediate_model = tf.keras.Model(inputs=model.input, outputs=layer_outputs)

# Dự đoán (forward pass qua tất cả layer)
intermediate_outputs = intermediate_model.predict(sample_input)

# In thông tin chi tiết
for i, (layer, output) in enumerate(zip(model.layers, intermediate_outputs)):
    print(f"\n===== Layer {i+1}: {layer.name} =====")
    print(f"Loại layer: {layer.__class__.__name__}")
    print(f"Hình dạng output: {output.shape}")
    # In vài phần tử đầu để xem
    flat_out = output.flatten()
    print("Giá trị vài phần tử đầu:", flat_out[:10])

# ====== PHÂN TÍCH LAYER CONV1 CHI TIẾT ======
conv1_layer = model.layers[0]  # Giả sử layer đầu là Conv1D
weights, biases = conv1_layer.get_weights()  # Lấy trọng số và bias
print("\n🎯 THÔNG TIN LAYER CONV1")
print(f"  Số filter: {weights.shape[-1]}")
print(f"  Kích thước kernel: {weights.shape[0]}")
print(f"  Số kênh đầu vào: {weights.shape[1]}")
print(f"  Hình dạng weights: {weights.shape} (kernel_size, in_channels, out_channels)")
print(f"  Bias shape: {biases.shape}\n")

# Chọn filter đầu tiên để minh họa
filter_idx = 0
w = weights[:, :, filter_idx]  # (kernel_size, in_channels)
b = biases[filter_idx]

print(f"🔹 Bộ lọc (filter) số {filter_idx}:")
print(w)
print(f"Bias = {b}\n")

# Input mẫu (1, length, channels)
input_signal = sample_input[0]  # (length, 2)
signal_ch0 = input_signal[:, 0]
signal_ch1 = input_signal[:, 1]

# ==== ✅ TÍNH TÍCH CHẬP ĐÚNG THEO TENSORFLOW (padding='same') ====
kernel_size = w.shape[0]
pad = kernel_size // 2  # zero-padding 2 bên
# Thêm padding để đảm bảo cùng chiều dài
x0 = np.pad(signal_ch0, (pad, pad), mode='constant')
x1 = np.pad(signal_ch1, (pad, pad), mode='constant')

conv_output_manual = []
for t in range(len(signal_ch0)):
    # cross-correlation (TensorFlow không đảo ngược kernel)
    patch_ch0 = x0[t:t+kernel_size]
    patch_ch1 = x1[t:t+kernel_size]
    conv_val = np.sum(patch_ch0 * w[:, 0]) + np.sum(patch_ch1 * w[:, 1]) + b
    conv_output_manual.append(conv_val)
conv_output_manual = np.array(conv_output_manual)

# So sánh với output thật từ model
conv_output_model = intermediate_outputs[0][0, :, filter_idx]  # (timesteps,)

print("🔸 Một vài bước đầu của tích chập (manual):")
for t in range(5):
    print(f"Step {t}: ", end="")
    print(f"({x0[t:t+kernel_size]} * {w[:,0]}) + "
          f"({x1[t:t+kernel_size]} * {w[:,1]}) + {b:.4f} "
          f"= {conv_output_manual[t]:.4f}")

print("\n🔹 So sánh manual vs model (5 phần tử đầu):")
print(np.stack([conv_output_manual[:5], conv_output_model[:5]], axis=1))
print("(Cột 0 = tính tay, Cột 1 = TensorFlow)\n")

# ==== VẼ KẾT QUẢ SO SÁNH ====
plt.figure(figsize=(10,4))
plt.plot(conv_output_manual, label="Manual Conv", color='blue')
plt.plot(conv_output_model, '--', label="Model Conv", color='red')
plt.legend()
plt.title(f"Kết quả tích chập filter {filter_idx} (so sánh manual và model)")
plt.grid(True)
plt.show()

# ==============================================================================
# BỔ SUNG: VẼ CẢ BIỂU ĐỒ AUC VÀ ĐỒ THỊ ROC CÓ KÝ HIỆU (PHÙ HỢP BÀI BÁO)
# ==============================================================================
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import numpy as np
from itertools import cycle

# 1. TÍNH TOÁN ROC VÀ AUC CHO TỪNG LỚP (MULTICLASS OvR)
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(num_classes):
    # y_onehot[:, i]: Nhãn thực tế dạng One-hot của lớp i
    # y_pred_prob[:, i]: Xác suất dự đoán của lớp i từ mô hình
    fpr[i], tpr[i], _ = roc_curve(y_onehot[:, i], y_pred_prob[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# 2. KHỞI TẠO ĐỒ THỊ VỚI 2 SUBPLOTS SONG SONG
plt.figure(figsize=(16, 7)) # Kích thước lớn để chứa 2 biểu đồ

# --- SUBPLOT 1: BIỂU ĐỒ CỘT SO SÁNH AUC (TRỰC QUAN HÓA ĐIỂM SỐ) ---
plt.subplot(1, 2, 1) # (Hàng, Cột, Vị trí)
auc_values = [roc_auc[i] for i in range(num_classes)]
colors_bar = ['aqua', 'darkorange', 'cornflowerblue']

# Vẽ các cột
bars = plt.bar(label_classes, auc_values, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=1)

# Thêm giá trị số cụ thể lên đỉnh mỗi cột
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f'{yval:.3f}', 
             ha='center', va='bottom', fontweight='bold', fontsize=11)

# Định dạng biểu đồ cột
plt.ylim([0, 1.1]) # Giới hạn trục Y từ 0 đến 1.1 để chừa chỗ cho nhãn số
plt.ylabel('AUC Value', fontsize=12)
plt.xlabel('Class Label', fontsize=12)
plt.title('Area Under the Curve (AUC) Comparison', fontsize=14, fontweight='bold')
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)

# --- SUBPLOT 2: ĐỒ THỊ ROC CÓ KÝ HIỆU (PHÂN BIỆT KHI IN TRẮNG ĐEN) ---
plt.subplot(1, 2, 2)

# Thiết lập màu sắc và ký hiệu khác nhau cho từng lớp
# (Bạn có thể thay đổi màu sắc/ký hiệu ở đây)
colors_roc = ['blue', 'red', 'green']
markers_roc = ['o', 's', '^'] # Tròn, Vuông, Tam giác
line_styles = ['-', '--', '-.'] # Kiểu đường khác nhau tăng cường phân biệt

# Vẽ đường ROC cho từng lớp
for i, color, marker, ls in zip(range(num_classes), colors_roc, markers_roc, line_styles):
    plt.plot(fpr[i], tpr[i], 
             color=color, 
             linestyle=ls, 
             lw=2.5,
             marker=marker, 
             markevery=0.08, # Cứ mỗi 8% dữ liệu thì vẽ 1 ký hiệu
             markersize=9,
             label=f'Class {label_classes[i]} (AUC = {roc_auc[i]:.2f})')

# Vẽ đường chéo tham chiếu (Ngẫu nhiên)
plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier')

# Định dạng đồ thị ROC
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)', fontsize=12)
plt.ylabel('True Positive Rate (TPR)', fontsize=12)
plt.title('Receiver Operating Characteristic (ROC) Curves', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=11)
plt.grid(alpha=0.3, linestyle='--')
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)

# TỐI ƯU HÓA BỐ CỤC VÀ HIỂN THỊ
plt.tight_layout(pad=3.0) # Tăng khoảng cách giữa các subplot
plt.show()

# IN KẾT QUẢ ĐỊNG LƯỢNG RA CONSOLE
print("\n=== 📊 CHỈ SỐ AUC CHI TIẾT ===")
for i in range(num_classes):
    print(f"  Class {label_classes[i]:<10}: AUC = {roc_auc[i]:.4f}")
print("-" * 30)
average_auc = np.mean([roc_auc[i] for i in range(num_classes)])
print(f"  Average AUC       : {average_auc:.4f}")

plot_three_cases(X_proc, y_true, label_classes)