import os
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report
from torch.utils.data import DataLoader, Dataset
from collections import Counter

# Tốc độ cấu hình
MAX_WORDS = 10000
MAX_LEN = 120
BATCH_SIZE = 32
EPOCHS = 5
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("="*50)
print("BẮT ĐẦU CHƯƠNG TRÌNH SO SÁNH BASELINE")
print("="*50)

# 1. LOAD DATA TRAIN & TEST RIÊNG BIỆT
train_path = '../data/train_clean.csv'
test_path = '../data/test_clean.csv'

if not os.path.exists(train_path) or not os.path.exists(test_path):
    print(f"Lỗi: Không tìm thấy dữ liệu. Vui lòng chạy 1_prepare_data.py trước.")
    exit()

df_train = pd.read_csv(train_path).dropna()
df_test = pd.read_csv(test_path).dropna()

X_train = df_train['text'].values
y_train = df_train['label'].values

X_test = df_test['text'].values
y_test = df_test['label'].values

print(f"Dữ liệu Train (Từ train_clean.csv) : {len(X_train)} mẫu")
print(f"Dữ liệu Test  (Từ test_clean.csv)  : {len(X_test)} mẫu\n")

# ==========================================
# MÔ HÌNH 1: NAIVE BAYES (TF-IDF)
# ==========================================
print(">> Đang train mô hình 1: Naive Bayes (TF-IDF)...")
start_time = time.time()

vectorizer = TfidfVectorizer(max_features=MAX_WORDS)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

nb_preds = nb_model.predict(X_test_tfidf)
nb_acc = accuracy_score(y_test, nb_preds)
nb_f1 = f1_score(y_test, nb_preds, average='macro')
print(f"[Naive Bayes] Thời gian train: {time.time() - start_time:.2f}s | ACC: {nb_acc:.4f} | F1: {nb_f1:.4f}\n")

# ==========================================
# MÔ HÌNH 2: SVM (Linear Kernel)
# ==========================================
print(">> Đang train mô hình 2: SVM (Linear Kernel) + TF-IDF...")
start_time = time.time()

svm_model = SVC(kernel='linear')
svm_model.fit(X_train_tfidf, y_train)

svm_preds = svm_model.predict(X_test_tfidf)
svm_acc = accuracy_score(y_test, svm_preds)
svm_f1 = f1_score(y_test, svm_preds, average='macro')
print(f"[SVM] Thời gian train: {time.time() - start_time:.2f}s | ACC: {svm_acc:.4f} | F1: {svm_f1:.4f}\n")

# ==========================================
# MÔ HÌNH 3: Bi-LSTM (PyTorch)
# ==========================================
print(f">> Đang train mô hình 3: BiLSTM (Sử dụng thiết bị: {DEVICE})...")
start_time = time.time()

# Tokenization Vocabulary (Word-level)
words = [word for text in X_train for word in text.split()]
vocab = {word: i + 2 for i, (word, _) in enumerate(Counter(words).most_common(MAX_WORDS - 2))}
vocab["<PAD>"] = 0
vocab["<UNK>"] = 1

def encode_text(text, vocab, max_len):
    encoded = [vocab.get(w, 1) for w in text.split()]
    if len(encoded) < max_len:
        encoded += [0] * (max_len - len(encoded))
    else:
        encoded = encoded[:max_len]
    return encoded

X_train_seq = torch.tensor([encode_text(t, vocab, MAX_LEN) for t in X_train], dtype=torch.long)
y_train_seq = torch.tensor(y_train, dtype=torch.long)
X_test_seq = torch.tensor([encode_text(t, vocab, MAX_LEN) for t in X_test], dtype=torch.long)
y_test_seq = torch.tensor(y_test, dtype=torch.long)

class TextDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y
    def __len__(self): return len(self.x)
    def __getitem__(self, idx): return self.x[idx], self.y[idx]

train_loader = DataLoader(TextDataset(X_train_seq, y_train_seq), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(TextDataset(X_test_seq, y_test_seq), batch_size=BATCH_SIZE)

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        
    def forward(self, text):
        embedded = self.embedding(text)
        _, (hidden, _) = self.lstm(embedded)
        # Nối forward và backward hidden states
        hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        return self.fc(hidden)

bilstm_model = BiLSTMClassifier(MAX_WORDS, 128, 64, 3).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(bilstm_model.parameters(), lr=0.001)

# Training Loop
bilstm_model.train()
for epoch in range(EPOCHS):
    total_loss = 0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
        optimizer.zero_grad()
        predictions = bilstm_model(batch_x)
        loss = criterion(predictions, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

# Evaluation Loop
bilstm_model.eval()
bilstm_preds = []
with torch.no_grad():
    for batch_x, _ in test_loader:
        batch_x = batch_x.to(DEVICE)
        predictions = bilstm_model(batch_x)
        bilstm_preds.extend(torch.argmax(predictions, dim=1).cpu().numpy())

bilstm_acc = accuracy_score(y_test, bilstm_preds)
bilstm_f1 = f1_score(y_test, bilstm_preds, average='macro')
print(f"[BiLSTM] Thời gian train ({EPOCHS} epochs): {time.time() - start_time:.2f}s | ACC: {bilstm_acc:.4f} | F1: {bilstm_f1:.4f}\n")

# ==========================================
# MÔ HÌNH 4: ViSoBERT (Fine-Tuned)
# ==========================================
print(f">> Đang load mô hình 4: ViSoBERT (Fine-Tuned) trên thiết bị {DEVICE}...")
from transformers import AutoTokenizer, AutoModelForSequenceClassification

start_time = time.time()
visobert_path = '../visobert_finetuned'

if os.path.exists(visobert_path):
    tokenizer = AutoTokenizer.from_pretrained(visobert_path)
    viso_model = AutoModelForSequenceClassification.from_pretrained(visobert_path).to(DEVICE)
    viso_model.eval()
    
    visobert_preds = []
    
    print(">> Đang chạy suy luận (Inference) bằng ViSoBERT...")
    with torch.no_grad():
        for text in X_test:
            inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128).to(DEVICE)
            outputs = viso_model(**inputs)
            pred_label = torch.argmax(outputs.logits, dim=1).item()
            visobert_preds.append(pred_label)
            
    viso_acc = accuracy_score(y_test, visobert_preds)
    viso_f1 = f1_score(y_test, visobert_preds, average='macro')
    print(f"[ViSoBERT] Thời gian suy luận: {time.time() - start_time:.2f}s | ACC: {viso_acc:.4f} | F1: {viso_f1:.4f}\n")
else:
    viso_acc = 0.0
    viso_f1 = 0.0
    print("[ViSoBERT] Chưa tìm thấy thư mục model đã train ở ../visobert_finetuned\n")

# ==========================================
# BÁO CÁO KẾT QUẢ TỔNG QUAN
# ==========================================
table_str = "="*65 + "\n"
table_str += f"{'BẢNG TỔNG KẾT ĐÁNH GIÁ MÔ HÌNH (ACCURACY & F1-SCORE)':^65}\n"
table_str += "="*65 + "\n"
table_str += f"{'THUẬT TOÁN':<35} | {'ACCURACY':<10} | {'F1-MACRO':<10}\n"
table_str += "-" * 65 + "\n"
table_str += f"{'1. Naive Bayes (Baseline TF-IDF)':<35} | {nb_acc*100:>8.2f}% | {nb_f1*100:>8.2f}%\n"
table_str += f"{'2. SVM (Linear Kernel)':<35} | {svm_acc*100:>8.2f}% | {svm_f1*100:>8.2f}%\n"
table_str += f"{'3. Bi-LSTM (Word Embedding)':<35} | {bilstm_acc*100:>8.2f}% | {bilstm_f1*100:>8.2f}%\n"

if viso_acc > 0:
    table_str += f"{'4. ViSoBERT (Fine-Tuned Mới Nhất)':<35} | {viso_acc*100:>8.2f}% | {viso_f1*100:>8.2f}%\n"
else:
    table_str += f"{'4. ViSoBERT (Fine-Tuned Mới Nhất)':<35} | {'N/A':>9} | {'N/A':>9}\n"
table_str += "="*65 + "\n"

print(table_str)

# Xuất kết quả ra file định dạng Markdown (.md)
output_dir = '../output'
os.makedirs(output_dir, exist_ok=True)
md_path = f'{output_dir}/benchmark_results.md'

with open(md_path, 'w', encoding='utf-8') as f:
    f.write("# BÁO CÁO KẾT QUẢ ĐÁNH GIÁ (BENCHMARK)\n\n")
    f.write("Dưới đây là so sánh trực quan về mặt hiệu năng giữa ViSoBERT và các thuật toán Baseline truyền thống / Học sâu cũ trên cùng một tập Test ẩn (`test_clean.csv`).\n\n")
    f.write("## Bảng Thông Số Chi Tiết\n\n")
    f.write("| Thuật Toán | Accuracy | F1-Macro |\n")
    f.write("|------------|----------|----------|\n")
    f.write(f"| 1. Naive Bayes (TF-IDF) | **{nb_acc*100:.2f}%** | **{nb_f1*100:.2f}%** |\n")
    f.write(f"| 2. SVM (Linear Kernel) | **{svm_acc*100:.2f}%** | **{svm_f1*100:.2f}%** |\n")
    f.write(f"| 3. Bi-LSTM (Word Embedding) | **{bilstm_acc*100:.2f}%** | **{bilstm_f1*100:.2f}%** |\n")
    if viso_acc > 0:
        f.write(f"| 4. **ViSoBERT (Fine-Tuned)** | **{viso_acc*100:.2f}%** | **{viso_f1*100:.2f}%** |\n")
    else:
        f.write("| 4. **ViSoBERT (Fine-Tuned)** | N/A | N/A |\n")

print(f">>> Đã lưu thành công file báo cáo điện tử tại: {md_path}")
