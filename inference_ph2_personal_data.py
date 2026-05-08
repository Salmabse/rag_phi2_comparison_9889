from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

model_path = "./phi2-finetuned_dolly2k"

tokenizer = AutoTokenizer.from_pretrained(model_path)

base_model = AutoModelForCausalLM.from_pretrained("microsoft/phi-2")
model = PeftModel.from_pretrained(base_model, model_path)

model.eval()

prompt = "Instruction: How do I start running?\nResponse:"
inputs = tokenizer(prompt, return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    temperature=0.7,
    top_p=0.9,
    do_sample=True
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
