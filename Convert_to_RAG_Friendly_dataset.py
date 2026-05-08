import json

INPUT_FILE = "personal_data.jsonl"
OUTPUT_FILE = "rag_personal_data.jsonl"

converted = 0
skipped = 0

with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
     open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:

    for line_num, line in enumerate(infile, 1):

        line = line.strip()

        if not line:
            continue

        try:
            obj = json.loads(line)

            # Get prompt and response
            prompt = obj.get("prompt", "").strip()
            response = obj.get("response", "").strip()

            # Skip empty rows
            if not prompt or not response:
                skipped += 1
                continue

            # Create RAG-friendly text
            rag_text = f"Question: {prompt} Answer: {response}"

            # Save as unified semantic chunk
            new_obj = {
                "text": rag_text
            }

            outfile.write(
                json.dumps(new_obj, ensure_ascii=False) + "\n"
            )

            converted += 1

        except Exception as e:
            print(f"Error at line {line_num}: {e}")
            skipped += 1

print(f"\nConverted: {converted}")
print(f"Skipped: {skipped}")
print(f"Saved to: {OUTPUT_FILE}")
