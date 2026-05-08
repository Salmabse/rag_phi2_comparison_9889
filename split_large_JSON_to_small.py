import os
import json

INPUT_FILE = "rag_dolly2k_gen_know.jsonl"
OUTPUT_DIR = "rag_split_jsonl"
CHUNK_SIZE = 100  # number of lines per file

os.makedirs(OUTPUT_DIR, exist_ok=True)

def write_chunk(chunk, index):
    output_path = os.path.join(OUTPUT_DIR, f"rag_dolly2k_part_{index}.jsonl")
    with open(output_path, "w", encoding="utf-8") as f:
        for item in chunk:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved: {output_path}")

chunk = []
file_index = 1

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line_num, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue

        obj = json.loads(line)
        chunk.append(obj)

        if len(chunk) == CHUNK_SIZE:
            write_chunk(chunk, file_index)
            file_index += 1
            chunk = []

# write remaining
if chunk:
    write_chunk(chunk, file_index)

print("Splitting completed!")
