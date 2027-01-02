import json

with open("Untitled.ipynb", encoding="utf-8") as file:
    notebook = json.load(file)

for i, cell in enumerate(notebook["cells"]):
    source = "".join(cell["source"])
    preview = source[:180].replace("\n", " ")
    print(f"Cell {i + 1} [{cell['cell_type']}]: {preview}")
