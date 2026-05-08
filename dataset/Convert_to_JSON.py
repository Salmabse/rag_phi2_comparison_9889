import json

input_file = "databricks-dolly-15k.jsonl"   # original dataset
output_file = "converted_dataset.jsonl"     # your format

max_samples = 2000   # limit for CPU training

converted_data = []

with open(input_file, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= max_samples:
            break
        
        data = json.loads(line)

        instruction = data.get("instruction", "").strip()
        context = data.get("context", "").strip()
        response = data.get("response", "").strip()

        # Build prompt
        if context:
            prompt = instruction + " " + context
        else:
            prompt = instruction

        new_sample = {
            "prompt": prompt,
            "response": response
        }

        converted_data.append(new_sample)

# Save as JSONL
with open(output_file, "w", encoding="utf-8") as f:
    for item in converted_data:
        f.write(json.dumps(item) + "\n")

print(f"Converted {len(converted_data)} samples!")
