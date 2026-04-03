import os
import torch
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

# ==========================================
# PHASE 2: FINE-TUNE / TRAIN MODEL
# ==========================================

print(">>> Tải mô hình và tokenizer (ViSoBERT)...")
model_path = './pretrained' # Load model đã được down bằng model_load.py trước đó
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3).to(device)

print(">>> Tải dữ liệu đã qua xử lý...")
train_df = pd.read_csv('./data/train_clean.csv')
train_ds = Dataset.from_pandas(train_df)

def tokenize_func(examples):
    return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=128)

print(">>> Mã hóa văn bản (Tokenization)...")
tokenized_train = train_ds.map(tokenize_func, batched=True)

# Tách 1 phần nhỏ dữ liệu ra làm tập eval trong lúc train
split_dataset = tokenized_train.train_test_split(test_size=0.1, seed=42)

training_args = TrainingArguments(
    output_dir="./visobert_finetuned",
    evaluation_strategy="epoch",  
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,     # Train thật 3 epochs
    weight_decay=0.01,
    use_cpu=(device == "cpu"),
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=split_dataset['train'],
    eval_dataset=split_dataset['test']
)

print(f">>> Bắt đầu Training nghiệm trên {device}...")
trainer.train()

# Lưu lại model sau train
trainer.save_model("./visobert_finetuned")
tokenizer.save_pretrained("./visobert_finetuned")
print(">>> Fine-tuning xong! Mô hình mới nhất đã lưu tại ./visobert_finetuned")
