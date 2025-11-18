import os
import re
import spacy
from PIL import Image, ImageDraw, ImageFont

# ---------- SETTINGS ----------
DATA_DIR = r"D:\Python\standard_inverted_index"
PATTERN = "text_file_"

# ---------- LOAD SPACY ----------
nlp = spacy.load("en_core_web_sm")

# ---------- SIMPLE STRONG STEMMER ----------
def simple_strong_stem(word):
    word = word.lower().strip()
    if len(word) <= 3:
        return word
    if word.endswith("ing") and len(word) > 5:
        word = re.sub(r"ing$", "", word)
        if word.endswith("l"):
            word = word[:-1]
    elif word.endswith("ed") and len(word) > 5:
        word = re.sub(r"ed$", "", word)
    elif word.endswith("es") and len(word) > 4:
        word = re.sub(r"es$", "", word)
    elif word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
        word = word[:-1]
    elif word.endswith("ly") or word.endswith("er") or word.endswith("est"):
        word = re.sub(r"(ly|er|est)$", "", word)
    elif word.endswith("ness") or word.endswith("able"):
        word = re.sub(r"(ness|able)$", "", word)

    special = {
        "travelling": "travel", "traveling": "travel", "traveler": "travel",
        "travellers": "travel", "travelled": "travel", "travels": "travel",
        "studies": "study", "studying": "study", "studied": "study",
        "children": "child", "feet": "foot", "better": "good", "best": "good"
    }
    return special.get(word, word)

# ---------- NORMALIZATION ----------
def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

# ---------- TOKENIZATION + STEMMING ----------
def tokenize_and_stem(text):
    doc = nlp(text)
    tokens = []
    for token in doc:
        if token.is_space or token.is_stop or token.is_punct:
            continue
        lemma = token.lemma_.lower()
        if lemma in {"-pron-", "be", "have", "do", "a", "the", "and"}:
            continue
        stemmed = simple_strong_stem(lemma)
        if len(stemmed) > 2 and stemmed.isalpha():
            tokens.append(stemmed)
    return tokens

# ---------- PURE PYTHON B-TREE WITH BEAUTIFUL PNG VISUALIZATION ----------
class BTreeNode:
    def __init__(self, leaf=True):
        self.leaf = leaf
        self.keys = []
        self.children = []
        self.postings = []

class BTree:
    def __init__(self, t=3):
        self.root = BTreeNode(leaf=True)
        self.t = t

    def insert(self, key, file_id):
        r = self.root
        if len(r.keys) == (2*self.t) - 1:
            s = BTreeNode(leaf=False)
            self.root = s
            s.children.append(r)
            self._split_child(s, 0)
            self._insert_non_full(s, key, file_id)
        else:
            self._insert_non_full(r, key, file_id)

    def _insert_non_full(self, x, k, file_id):
        i = len(x.keys) - 1
        if x.leaf:
            x.keys.append(None)
            x.postings.append(None)
            while i >= 0 and k < x.keys[i]:
                x.keys[i+1] = x.keys[i]
                x.postings[i+1] = x.postings[i]
                i -= 1
            x.keys[i+1] = k
            if x.postings[i+1] is None:
                x.postings[i+1] = set()
            x.postings[i+1].add(file_id)
        else:
            while i >= 0 and k < x.keys[i]:
                i -= 1
            i += 1
            if len(x.children[i].keys) == (2*self.t)-1:
                self._split_child(x, i)
                if k > x.keys[i]:
                    i += 1
            self._insert_non_full(x.children[i], k, file_id)

    def _split_child(self, x, i):
        t = self.t
        y = x.children[i]
        z = BTreeNode(leaf=y.leaf)
        x.children.insert(i+1, z)
        x.keys.insert(i, y.keys[t-1])
        z.keys = y.keys[t:]
        y.keys = y.keys[:t-1]
        if not y.leaf:
            z.children = y.children[t:]
            y.children = y.children[:t]
        if y.leaf:
            z.postings = y.postings[t:]
            y.postings = y.postings[:t-1]

    def search(self, k):
        return self._search(self.root, k)

    def _search(self, x, k):
        i = 0
        while i < len(x.keys) and k > x.keys[i]:
            i += 1
        if i < len(x.keys) and k == x.keys[i]:
            return x.postings[i] if x.leaf else None
        if x.leaf:
            return None
        return self._search(x.children[i], k)

    # Visualization function remains unchanged
    def visualize(self, filename="MY_BEAUTIFUL_BTREE.png"):
        nodes = []
        edges = []

        def traverse(node, x=600, y=50, level=0, parent_id=None):
            if not node:
                return
            node_id = len(nodes)

            if node.leaf:
                items = [f"{k}[{','.join(map(str,sorted(p)))}]" for k,p in zip(node.keys, node.postings) if p]
                label = " | ".join(items) if items else "empty"
                color = (200, 240, 255)
            else:
                label = " | ".join(node.keys)
                color = (255, 250, 200)

            nodes.append((node_id, label, x, y, color))

            if parent_id is not None:
                edges.append((parent_id, node_id))

            if not node.leaf:
                child_count = len(node.children)
                width = max(800, child_count * 200)
                start_x = x - width // 2
                for i, child in enumerate(node.children):
                    child_x = start_x + (i + 0.5) * width / child_count
                    traverse(child, child_x, y + 120, level + 1, node_id)

        traverse(self.root)

        if not nodes:
            print("Tree is empty!")
            return

        min_x = min(n[2] for n in nodes)
        max_x = max(n[2] for n in nodes)
        max_y = max(n[3] for n in nodes)
        width = max(1200, int(max_x - min_x + 400))
        height = int(max_y + 200)

        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)

        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except:
            font = ImageFont.load_default()

        for p_id, c_id in edges:
            px, py = nodes[p_id][2], nodes[p_id][3] + 30
            cx, cy = nodes[c_id][2], nodes[c_id][3] - 30
            draw.line([(px, py), (cx, cy)], fill=(100, 100, 100), width=2)

        for nid, label, x, y, color in nodes:
            padding = 20
            text_width = draw.textlength(label, font=font)
            box_w = text_width + padding * 2
            box_h = 60
            draw.rounded_rectangle(
                [(x - box_w//2, y - box_h//2), (x + box_w//2, y + box_h//2)],
                radius=15, fill=color, outline=(80, 80, 80), width=2
            )
            draw.text((x, y), label, anchor="mm", font=font, fill=(0, 0, 0))

        img.save(filename, "PNG")
        print(f"\nSUCCESS! B-Tree saved as: {os.path.abspath(filename)}")
        print("Open the PNG — it's GORGEOUS!\n")


# ---------- MAIN ----------
def process_all_files():
    index = BTree(t=3)

    files = [f for f in os.listdir(DATA_DIR) if f.startswith(PATTERN) and f.endswith(".txt")]
    files.sort()
    paths = [os.path.join(DATA_DIR, f) for f in files]

    if not paths:
        print("No files found!")
        return

    print(f"Processing {len(paths)} files...")

    for file_id, path in enumerate(paths, 1):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        tokens = tokenize_and_stem(normalize_text(text))
        for token in set(tokens):
            index.insert(token, file_id)

    print("Index built!")

    # ---------- PRINT STANDARD INVERTED INDEX ----------
    def collect_inverted_index(node, inv):
        if node.leaf:
            for key, posts in zip(node.keys, node.postings):
                if posts:
                    inv[key] = sorted(posts)
        else:
            for i in range(len(node.keys)):
                collect_inverted_index(node.children[i], inv)
            collect_inverted_index(node.children[-1], inv)

    inverted = {}
    collect_inverted_index(index.root, inverted)

    print("\n===== STANDARD INVERTED INDEX =====\n")
    for term in sorted(inverted.keys()):
        print(f"{term} : {inverted[term]}")
    print("\n===== END OF INVERTED INDEX =====\n")

    # ---------- DRAW TREE ----------
    index.visualize("MY_BEAUTIFUL_BTREE.png")

    print("Search ready! Type 'exit' to quit.\n")

    while True:
        q = input("Search (or type 'exit'): ").strip()
        if q.lower() == "exit":
            print("Goodbye!")
            break
        if not q:
            continue
        stem = simple_strong_stem(q)
        result = index.search(stem)
        if result:
            print(f"'{q}' → '{stem}' found in files: {sorted(result)}")
        else:
            print(f"'{q}' → '{stem}' NOT FOUND")


if __name__ == "__main__":
    process_all_files()
