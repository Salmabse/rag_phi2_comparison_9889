import json
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet


def load_json_auto(json_file):
    """
    Automatically handles:
    - Normal JSON (list/dict)
    - JSONL (one JSON object per line)
    """

    with open(json_file, "r", encoding="utf-8") as f:
        content = f.read().strip()

        # Case 1: Normal JSON
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

    # Case 2: JSONL fallback
    data = []
    with open(json_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))

    return data


def json_to_pdf(json_file, pdf_file):

    # Load JSON safely (handles JSON + JSONL)
    data = load_json_auto(json_file)

    doc = SimpleDocTemplate(pdf_file)
    styles = getSampleStyleSheet()
    content = []

    content.append(Paragraph("JSON Analysis Report", styles["Title"]))
    content.append(Spacer(1, 12))

    def add_data(obj, indent=0):

        if isinstance(obj, dict):
            for k, v in obj.items():
                content.append(Paragraph(f"<b>{k}:</b>", styles["Normal"]))
                add_data(v, indent + 1)

        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                content.append(Paragraph(f"[{i}]", styles["Normal"]))
                add_data(item, indent + 1)

        else:
            content.append(Paragraph(str(obj), styles["Normal"]))
            content.append(Spacer(1, 6))

    add_data(data)

    doc.build(content)
    print("PDF created successfully!")


# Run
json_to_pdf("personal_data.jsonl", "personal_data.pdf")
