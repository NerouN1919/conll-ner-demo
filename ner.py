"""English CoNLL-2003 NER. Inference uses only the Python standard library."""
from functools import lru_cache
import gzip
import json
import re

LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
LABEL_IDS = range(len(LABELS))

@lru_cache(maxsize=32768)
def shape(word):
    abstract = re.sub("[A-Z]", "X", word)
    abstract = re.sub("[a-z]", "x", abstract)
    abstract = re.sub("[0-9]", "d", abstract)
    return re.sub(r"([Xxd])\1+", r"\1", abstract)

def feature_names(tokens):
    terms = ["<BOS>", "<BOS>"] + [t.lower() for t in tokens] + ["<EOS>", "<EOS>"]
    shapes = ["<BOS>"] + [shape(t) for t in tokens] + ["<EOS>"]
    for i, token in enumerate(tokens):
        left2, left, low, right, right2 = terms[i:i+5]
        prev, sh, nxt = shapes[i:i+3]
        features = ["bias", "word="+token, "lower="+low, "shape="+sh,
                    "left="+left, "right="+right, "left2="+left2, "right2="+right2,
                    "leftShape="+prev, "rightShape="+nxt, "shapePairL="+prev+"|"+sh,
                    "shapePairR="+sh+"|"+nxt, "left+shape="+left+"|"+sh,
                    "shape+right="+sh+"|"+right]
        for length in range(1,min(4,len(low))+1):
            features.extend([f"prefix{length}={low[:length]}",f"suffix{length}={low[-length:]}"])
        yield features

def predict(tokens, weights, transitions):
    back = []
    score = None
    for names in feature_names(tokens):
        contributions = [weights[name] for name in names if name in weights]
        emissions = [sum(row[tag] for row in contributions) for tag in LABEL_IDS]
        best, parents = [], []
        for tag, emission in enumerate(emissions):
            inside = LABELS[tag].startswith("I-")
            if score is None:
                best.append(float("-inf") if inside else transitions[9][tag] + emission)
                parents.append(None)
            else:
                candidates = (tag-1,tag) if inside else LABEL_IDS
                prev = max(candidates,key=lambda p: score[p]+transitions[p][tag])
                parents.append(prev)
                best.append(score[prev]+transitions[prev][tag]+emission)
        score = best
        back.append(parents)
    if not score:
        return []
    out = [max(LABEL_IDS,key=score.__getitem__)]
    for row in back[:0:-1]:
        out.append(row[out[-1]])
    return out[::-1]

def spans(labels):
    result = []
    for i, idx in enumerate(labels):
        label = LABELS[idx]
        if idx == 0: continue
        kind = label[2:]
        if label.startswith("I-") and result and result[-1][1:] == [i,kind]:
            result[-1][1] += 1
        else:
            result.append([i,i+1,kind])
    return result

def load_model(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def tag_sentence(tokens, model):
    ids = predict(tokens, model["emissions"], model["transitions"])
    return [LABELS[i] for i in ids], spans(ids)


_WORD = re.compile(
    r"(?:[^\W\d_]\.){2,}|(?:Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|Inc|Ltd)\.|"
    r"\d+(?:[.,:/-]\d+)+|\w+(?:[-‐‑’']\w+)*|[^\s]"
)
_SUFFIX = re.compile(r"(.+?)(n['’]t|['’](?:s|re|ve|ll|d|m))$", re.I)


def token_groups(text):
    """Produce one list of (token, start, end) per sentence or input line."""
    for line in re.finditer(r"[^\r\n]+", text):
        group = []
        end_of_sentence = False
        for match in _WORD.finditer(line.group()):
            word = match.group()
            if end_of_sentence and word not in {'.', '!', '?', '…', '"', "'", '”', '’', '»', ')', ']', '}'}:
                yield group
                group = []
                end_of_sentence = False
            start = line.start() + match.start()
            parts = _SUFFIX.fullmatch(word)
            for part in parts.groups() if parts else [word]:
                group.append((part, start, start + len(part)))
                start += len(part)
            end_of_sentence |= word in {'.', '!', '?', '…'}
        if group:
            yield group


def analyse(text, model):
    """Return character spans in the original text (Python string indices)."""
    entities = []
    for group in token_groups(text):
        tokens = [word for word, start, end in group]
        _, mentions = tag_sentence(tokens, model)
        for first, stop, kind in mentions:
            start, end = group[first][1], group[stop - 1][2]
            entities.append({"text": text[start:end], "type": kind,
                             "start": start, "end": end})
    return entities
