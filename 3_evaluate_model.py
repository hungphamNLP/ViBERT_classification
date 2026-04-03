import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# PHASE 3: ĐÁNH GIÁ (EVALUATION - INFERENCE)
# ==========================================

print(">>> Đánh giá hiệu năng trên tập Test...")
model_path = './visobert_finetuned' # Thư mục model vừa huấn luyện xong (Nếu lấy model cũ thì điền './pretrained')
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3).to(device)

# Map labels number to text
label_map = {0: 'NEG', 1: 'POS', 2: 'NEU'}

test_df = pd.read_csv('./data/test_clean.csv')

def analyze(text):
    inputs = tokenizer.encode_plus(
        text, return_tensors="pt", max_length=128, truncation=True, padding='max_length'
    )
    input_ids = inputs['input_ids'].to(device)
    mask = inputs['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=mask)
        scores = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
        pred_idx = np.argmax(scores)
        return pred_idx

y_true = []
y_pred = []

print(f">>> Bắt đầu dự đoán {len(test_df)} mẫu test...")
for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
    text = str(row['text'])
    true_label = int(row['label'])

    pred_label = analyze(text)

    y_true.append(true_label)
    y_pred.append(pred_label)

# Tính metrics như tác giả
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
rec = recall_score(y_true, y_pred, average='macro')
f1 = f1_score(y_true, y_pred, average='macro')
cm = confusion_matrix(y_true, y_pred)

print(f"\n--- KẾT QUẢ ĐÁNH GIÁ TRÊN {len(y_true)} MẪU TEST ---")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-Score:  {f1:.4f}\n")
print(classification_report(y_true, y_pred, target_names=['NEG', 'POS', 'NEU'], digits=4))

# Vẽ Confusion Matrix PDF
labels = ['NEG', 'POS', 'NEU']
plt.figure(figsize=(6, 5), dpi=100)
df_cm = pd.DataFrame(cm, index=labels, columns=labels)
sns.heatmap(df_cm, annot=True, cmap="Blues", fmt="g")
plt.title("Confusion Matrix (ViSoBERT)")
plt.ylabel('True labels')
plt.xlabel('Predicted labels')

os.makedirs('./output', exist_ok=True)
plt.savefig('./output/confusion_matrix.pdf', dpi=300, bbox_inches='tight')
print(">>> Đã xuất biểu đồ ma trận nhầm lẫn tại ./output/confusion_matrix.pdf")
