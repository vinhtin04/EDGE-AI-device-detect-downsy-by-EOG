# ==============================================================================
# CNN1D + Khảo sát tỷ lệ kết hợp Hybrid Weights (Confidence < 60%)
# Đánh giá toàn diện: Accuracy, Precision, Recall, F1-Score (5-Fold CV)
# ==============================================================================

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

# ====== CONFIG ======
CSV_PATH = "windowed_labeled_blink.csv"
EPOCHS = 40
BATCH_SIZE = 32
THRESHOLD_PROB = 0.6   # Ngưỡng tin cậy của CNN (tau = 0.6)
ALPHA = 0.0008
K = 2.5
NUM_FOLDS = 5          
SEED = 42

# Tỷ lệ khảo sát dạng (w_cnn, w_thr)
HYBRID_RATIOS = [
    (0.0, 1.0),   # 0:100 (Thuần thuật toán ngưỡng)
    (0.2, 0.8),   # 20:80
    (0.4, 0.6),   # 40:60
    (0.6, 0.4),   # 60:40
    (0.8, 0.2),   # 80:20
    (1.0, 0.0)    # 100:0 (Thuần CNN khi không tự tin)
]

# ====== 1. LOAD CSV + CLEAN LABEL ======
df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
df.iloc[:, -1] = df.iloc[:, -1].astype(str).str.strip().str.lower()

X = df.iloc[:, :-1].astype(np.float32).values
y_str = df.iloc[:, -1].values

label_map = {'flat': 0, 'falling': 1, 'rising': 2}
y = pd.Series(y_str).map(label_map)

if y.isna().sum() > 0:
    raise ValueError("❌ Có label không hợp lệ trong CSV")

y = y.values.astype(np.int32)
num_classes = 3

# ====== 2. PREPROCESSING (2 CHANNELS) ======
# Khảo sát sự kết hợp thuật toán ngưỡng bắt buộc phải dựa trên cấu hình 2 kênh (Raw + Tốc độ biến thiên)
X_norm = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)
diffs = np.diff(X_norm, prepend=X_norm[:, :1], axis=1)
X_2ch = np.stack([X_norm, diffs], axis=-1)

y_onehot = tf.keras.utils.to_categorical(y, num_classes)
skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)

# Từ điển lưu kết quả khảo sát tỷ lệ
survey_results = {
    "Tỷ lệ (CNN : Threshold)": [],
    "Accuracy": [],
    "Precision": [],
    "Recall": [],
    "F1-Score": []
}

# ====== 3. HUẤN LUYỆN K-FOLD (CỐ ĐỊNH MODEL ĐỂ KHẢO SÁT CHÍNH XÁC) ======
print(f"🔄 Bước 1: Huấn luyện cố định {NUM_FOLDS}-Fold trên cấu hình 2 kênh...")

# Mảng lưu dự đoán xác suất và thông tin hình thái phục vụ cho khảo sát hậu xử lý nhanh
all_y_probs = []
all_diff_means = []
all_y_tests = []
all_test_indices = []

for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_2ch, y)):
    X_train, X_test = X_2ch[train_idx], X_2ch[test_idx]
    y_train, y_test = y_onehot[train_idx], y_onehot[test_idx]
    y_train_raw, y_test_raw = y[train_idx], y[test_idx]
    
    class_weights = dict(enumerate(compute_class_weight('balanced', classes=np.unique(y_train_raw), y=y_train_raw)))
    
    # Khởi tạo kiến trúc mạng chuẩn theo bài báo (6,947 parameters)
    model = models.Sequential([
        layers.Conv1D(16, 3, activation='relu', padding='same', input_shape=X_train.shape[1:]),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Conv1D(16, 5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Flatten(),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.1, class_weight=class_weights, verbose=0)
    
    # Dự đoán xác suất lớp ngõ ra (Softmax)
    y_prob = model.predict(X_test, verbose=0)
    
    all_y_probs.append(y_prob)
    all_diff_means.append(diffs[test_idx].mean(axis=1))
    all_y_tests.append(y_test_raw)
    all_test_indices.append(test_idx)
    print(f"  -> Hoàn thành Fold {fold_idx + 1}/{NUM_FOLDS}")

# ====== 4. VÒNG LẶP KHẢO SÁT TỶ LỆ (HYBRID WEIGHTS SURVEY) ======
print(f"\n🔄 Bước 2: Bắt đầu khảo sát {len(HYBRID_RATIOS)} tỷ lệ kết hợp...")

for w_cnn, w_thr in HYBRID_RATIOS:
    ratio_str = f"{int(w_cnn*100)} : {int(w_thr*100)}"
    print(f" 🚀 Đang đánh giá tỷ lệ {ratio_str}...")
    
    fold_accs, fold_pres, fold_recs, fold_f1s = [], [], [], []
    
    # Đánh giá lại trên từng Fold ứng với tỷ lệ trọng số hiện tại
    for fold_idx in range(NUM_FOLDS):
        y_prob = all_y_probs[fold_idx]
        diff_mean = all_diff_means[fold_idx]
        y_test_raw = all_y_tests[fold_idx]
        
        # Khởi tạo mảng động tính toán EMA
        mean_ema = 0.0
        std_ema = np.std(diff_mean[:10]) + 1e-6
        
        y_pred_final = []
        for i, prob in enumerate(y_prob):
            v = diff_mean[i]
            # Cập nhật ngưỡng thích ứng cục bộ (EMA) theo dòng thời gian dữ liệu test
            mean_ema = (1 - ALPHA) * mean_ema + ALPHA * v
            std_ema = (1 - ALPHA) * std_ema + ALPHA * abs(v - mean_ema)
            thr_pos = mean_ema + K * std_ema
            thr_neg = -mean_ema - K * std_ema
            
            max_p = prob.max()
            
            # Nếu CNN tự tin (>= Ngưỡng 0.6) -> Tin hoàn toàn vào CNN
            if max_p >= THRESHOLD_PROB:
                label = prob.argmax()
            # Nếu CNN không tự tin (< 0.6) -> Áp dụng công thức lai (Hybrid Policy)
            else:
                # Tạo vector xác suất One-Hot từ thuật toán ngưỡng quy định (Deterministic Vector H)
                H = np.zeros(num_classes)
                if v > thr_pos:
                    H[2] = 1.0  # rising
                elif v < thr_neg:
                    H[1] = 1.0  # falling
                else:
                    H[0] = 1.0  # flat
                
                # Tính tổng trọng số kết hợp giữa phân phối mềm Softmax và luật cứng H
                combined_prob = w_cnn * prob + w_thr * H
                label = combined_prob.argmax()
                
            y_pred_final.append(label)
            
        y_pred = np.array(y_pred_final)
        
        # Tính toán 4 chỉ số
        acc = np.mean(y_pred == y_test_raw)
        pre, rec, f1, _ = precision_recall_fscore_support(y_test_raw, y_pred, average='macro', zero_division=0)
        
        fold_accs.append(acc)
        fold_pres.append(pre)
        fold_recs.append(rec)
        fold_f1s.append(f1)
        
    # Lưu kết quả Mean ± Std
    survey_results["Tỷ lệ (CNN : Threshold)"].append(ratio_str)
    survey_results["Accuracy"].append(f"{np.mean(fold_accs):.4f} (±{np.std(fold_accs):.4f})")
    survey_results["Precision"].append(f"{np.mean(fold_pres):.4f} (±{np.std(fold_pres):.4f})")
    survey_results["Recall"].append(f"{np.mean(fold_recs):.4f} (±{np.std(fold_recs):.4f})")
    survey_results["F1-Score"].append(f"{np.mean(fold_f1s):.4f} (±{np.std(fold_f1s):.4f})")

# ====== 5. IN BẢNG BÁO CÁO KẾT QUẢ KHẢO SÁT ======
print("\n" + "="*95)
print("🎯 BẢNG KHẢO SÁT TỶ LỆ KẾT HỢP HYBRID WEIGHTS KHI ĐỘ TỰ TIN < 60%")
print("="*95)
df_survey = pd.DataFrame(survey_results)
print(df_survey.to_string(index=False))
print("="*95)
print("💡 Gợi ý: Hãy chọn tỷ lệ có chỉ số F1-Score (hoặc Accuracy) cao nhất để cấu hình cho hệ thống!")