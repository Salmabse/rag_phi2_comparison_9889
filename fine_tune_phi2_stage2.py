import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import PeftModel

# -------------------------
# Config
# -------------------------
BASE_MODEL = "microsoft/phi-2"
PREV_MODEL_PATH = "./phi2-finetuned_dolly2k"   # your stage-1 model
NEW_MODEL_PATH = "./phi2-final"                # stage-2 output
MAX_LENGTH = 128
dataloader_pin_memory=False

# -------------------------
# Load Tokenizer
# -------------------------
tokenizer = AutoTokenizer.from_pretrained(PREV_MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token

# -------------------------
# Load Base Model
# -------------------------
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32
)

# -------------------------
# Load EXISTING LoRA (Stage 1)
# -------------------------
#model = PeftModel.from_pretrained(
#    model,
#    PREV_MODEL_PATH
#)
model = PeftModel.from_pretrained(
    model,
    PREV_MODEL_PATH,
    is_trainable=True   # 🔥 IMPORTANT
)

print(model)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())

print(f"Trainable params: {trainable}")
print(f"Total params: {total}")
print(f"Trainable %: {100 * trainable / total:.6f}")

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Trainable params:", trainable)
#model.train()   # IMPORTANT
# -------------------------
# Load Personal Dataset
# -------------------------
dataset = load_dataset(
    "json",
    data_files="./dataset/personal_data.jsonl"
)["train"]

# -------------------------
# Format Dataset
# -------------------------
def format_example(example):
    full_text = example["prompt"] + " " + example["response"]

    tokens = tokenizer(
        full_text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

dataset = dataset.map(format_example, remove_columns=dataset.column_names)

# -------------------------
# Training Arguments
# -------------------------
training_args = TrainingArguments(
    output_dir=NEW_MODEL_PATH,
    per_device_train_batch_size=1,
    num_train_epochs=2,
    learning_rate=1e-4,       # LOWER than stage 1
    logging_steps=5,
    save_steps=20,
    fp16=False,
    report_to="none"
)

# -------------------------
# Trainer
# -------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

# -------------------------
# Train (Stage 2)
# -------------------------
#trainer.train()

# Train (Stage 2) and store result
train_result = trainer.train()

# ✅ Print final loss
metrics = train_result.metrics
#print("Final Training Loss:", metrics.get("train_loss"))
print("Final Training Loss:", metrics.get("train_loss", "Not available"))
# -------------------------
# Save FINAL model
# -------------------------
model.save_pretrained(NEW_MODEL_PATH)
tokenizer.save_pretrained(NEW_MODEL_PATH)

print("✅ Stage 2 training complete!")
