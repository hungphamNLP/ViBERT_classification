import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

# 1. Chuẩn bị một mini dataset tự biên soạn
data = {
    "text": [
        "Sản phẩm quá tệ, dùng một ngày đã hỏng",  # 0: Negative
        "Chất lượng kém, giao hàng cực chậm",      # 0
        "Tuyệt vời! Dùng rất mượt, đáng tiền",     # 1: Positive
        "Sản phẩm đẹp, shop tư vấn nhiệt tình",    # 1
        "Bình thường, không có gì đặc sắc",        # 2: Neutral
        "Chất lượng tậm ổn so với tầm giá",        # 2
        "Giao sai hàng, bực cả mình",              # 0
        "Quá đỉnh, mình sẽ ủng hộ tiếp",           # 1
        "Hàng dùng được, đóng gói chắc chắn",      # 2
    ],
    "label": [0, 0, 1, 1, 2, 2, 0, 1, 2] # 0: NEG, 1: POS, 2: NEU
}

dataset = Dataset.from_dict(data)

# Chỉ dùng CPU hoặc CUDA tùy môi trường
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)
model_path = './pretrained'
print("Loading model/tokenizer from:", model_path)

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3).to(device)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=64)

tokenized_datasets = dataset.map(tokenize_function, batched=True)

# Chia tập nhỏ để train(6) / test(3)
split_dataset = tokenized_datasets.train_test_split(test_size=0.33, seed=42)
train_dataset = split_dataset['train']
eval_dataset = split_dataset['test']

training_args = TrainingArguments(
    output_dir="./xlnet_finetuned",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=2,
    num_train_epochs=3,
    weight_decay=0.01,
    use_cpu=(device == "cpu"),
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
)

print("--- BẮT ĐẦU TRAINING ---")
trainer.train()

print("--- BẮT ĐẦU ĐÁNH GIÁ (TEST) ---")
metrics = trainer.evaluate()
print("Kết quả đánh giá:", metrics)

# Test nhanh kết quả
print("--- TEST INFERENCE NHANH ---")
test_sentence = "Máy này xài cũng được, không tệ lắm"
encoded = tokenizer(test_sentence, return_tensors="pt").to(device)
with torch.no_grad():
    logits = model(**encoded).logits
    pred = torch.argmax(logits, dim=-1).item()

labels_map = {0: "Negative", 1: "Positive", 2: "Neutral"}
print(f"Câu: '{test_sentence}' -> Dự đoán: {labels_map[pred]}")
