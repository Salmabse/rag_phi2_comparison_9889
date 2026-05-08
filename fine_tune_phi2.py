import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model

# -------------------------
# Config
# -------------------------
MODEL_NAME = "microsoft/phi-2"   # small model for CPU
MAX_LENGTH = 256
# -------------------------
# Resume Download FIRST
# -------------------------
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="microsoft/phi-2",
    resume_download=True
)

# -------------------------
# Load Tokenizer
# -------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

# -------------------------
# Load Model (CPU)
# -------------------------
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,   # CPU safe
    device_map=None              # no GPU
)

# -------------------------
# Apply LoRA
# -------------------------
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "dense"], # Phi-2 specific
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# -------------------------
# Load Dataset
# -------------------------
dataset = load_dataset("json", data_files="converted_dataset.jsonl")


def format_example(example):
    instruction = example.get("instruction", "")
    context = example.get("context", "")
    response = example.get("response", "")

    if instruction is None:
        instruction = ""
    if response is None:
        response = ""

    if context:
        prompt = f"Instruction: {instruction}\nContext: {context}\nResponse:"
    else:
        prompt = f"Instruction: {instruction}\nResponse:"

    full_text = prompt + " " + response

    tokens = tokenizer(
        full_text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

#dataset = dataset.map(format_example)
print(dataset.column_names)
print(dataset["train"][0])

dataset = dataset["train"].map(
    format_example,
    remove_columns=dataset["train"].column_names
)

# -------------------------
# Training Arguments
# -------------------------
training_args = TrainingArguments(
    output_dir="./phi2-finetuned",
    per_device_train_batch_size=1,   # CPU friendly
    num_train_epochs=3,
    logging_steps=10,
    save_steps=50,
    learning_rate=2e-4,
    fp16=False,                     # CPU → no FP16
    report_to="none"
)

# -------------------------
# Trainer
# -------------------------
print(type(dataset))
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

# -------------------------
# Train
# -------------------------
trainer.train()

# -------------------------
# Save Model
# -------------------------
model.save_pretrained("./phi2-finetuned_dolly2k")
tokenizer.save_pretrained("./phi2-finetuned_dolly2k")
