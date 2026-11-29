"""Show token tags and entity boundaries. Run from the project directory."""
from pathlib import Path
from ner import load_model, tag_sentence

model = load_model(Path(__file__).with_name("model.json.gz"))
tokens = "Italy recalled Marcello Cuttitta".split()
tags, mentions = tag_sentence(tokens, model)
for token, tag in zip(tokens, tags):
    print(f"{token:10} {tag}")
for start, stop, kind in mentions:
    print(kind, " ".join(tokens[start:stop]))
