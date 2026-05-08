import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# -------------------------
# Load Base Model
# -------------------------
base_model = "microsoft/phi-2"
model_path = "./phi2-finetuned_dolly2k"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype=torch.float32
)

# Load LoRA weights
model = PeftModel.from_pretrained(model, model_path)

model.eval()

# -------------------------
# Chat Loop
# -------------------------
print("\n🤖 Phi-2 Fine-Tuned Chat (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    prompt = f"Instruction: {user_input}\nResponse:"

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            temperature=0.7,
            top_p=0.9
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Clean output
    response = response.split("Response:")[-1].strip()

    print("Model:", response)
    print("-" * 50)
