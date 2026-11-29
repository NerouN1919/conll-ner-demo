"""Fetch the pinned CoNLL-03 files and convert two columns to JSON for training."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow.parquet as pq


REVISION = "1301e71165e0ddf97d086eaea193f8f4ecdd46e3"
BASE = f"https://huggingface.co/datasets/lukasgarbas/conll-03/resolve/{REVISION}/data"
SHA256 = {
    "train.parquet": "4a8eb767b8d2bf4daed9c931770749337e414b928676ba419fefd08f5d823ed3",
    "validation.parquet": "cade413b61722ec41c2377604910a41a91c385c8894abf2034dbc39b8e9ac385",
    "test.parquet": "63bde81721007707a28b01f68499b0b26dec8d238601a98c59cdaa70b231d911",
    "metadata.json": "d128269334b8038f2bf51a6e2f1ffd5bc77c552a0634471e38b13bc63643ea88",
}


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        target = folder / name
        if not target.exists():
            request = Request(f"{BASE}/{name}", headers={"User-Agent": "CoNLL-coursework/1.0"})
            with urlopen(request, timeout=120) as response:
                target.write_bytes(response.read())
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum does not match: {target}. Remove and retry.")
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    assert meta["label_maps"]["ner_tags"] == [
        "O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
    for split, count in meta["num_rows"].items():
        rows = pq.read_table(folder / f"{split}.parquet", columns=["tokens", "ner_tags"]).to_pylist()
        assert len(rows) == count
        for record in rows:
            tokens, tags = record["tokens"], record["ner_tags"]
            assert tokens and len(tokens) == len(tags) and all(0 <= tag <= 8 for tag in tags)
            for i, tag in enumerate(tags):
                if tag and tag % 2 == 0:
                    assert i > 0 and tags[i - 1] in (tag - 1, tag), (split, tokens, tags)
        with (folder / f"{split}.json").open("w", encoding="utf-8") as out:
            json.dump([[r["tokens"], r["ner_tags"]] for r in rows], out, ensure_ascii=False, separators=(",", ":"))
        print(f"{split}: {count} sentences, {sum(len(r['tokens']) for r in rows)} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent / "data")
    prepare(parser.parse_args().dir)

