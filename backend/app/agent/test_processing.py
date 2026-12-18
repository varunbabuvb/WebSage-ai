
from pathlib import Path

from app.agent.text_processing import (
    process_webpage,
    
)

html_path = Path(__file__).resolve().parents[2] / "sample.html"
html = html_path.read_text(encoding="utf-8")

# 1. Diagnose the description HTML


# 2. Process the webpage
chunks, markdown_text = process_webpage(html)

print(f"\nTotal chunks: {len(chunks)}")

for i, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {i} ---\n")
    print(chunk)

print("\n=== MARKDOWN BEFORE SPLITTING ===")
print(markdown_text)
print("=== END ===")
