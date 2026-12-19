"""Part 1: choose the right dictionary translation for a code-switched English word.

The released code always takes the first MUSE entry. This tool builds, for every ambiguous English token in MTOP,
the candidate list plus a gold label from the human parallel translation (MTOP ids are shared across languages),
runs a set of selectors, scores them against gold, and exports tables for train_mtop_adapterv2.py --translation_table.

Run from continual_learning_lrls/:
  python translation_choice.py candidates
  python translation_choice.py score --selector labse --split eval
  python translation_choice.py evaluate
  python translation_choice.py table --selector oracle

Output lives in part1/{cands,choices,tables}. An item is one (sentence, token position) with several candidates.
"""
import argparse, collections, hashlib, json, math, os, random, re, sys, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DATA = os.path.join(ROOT, "data", "mtop", "mtop")
DICTS = os.path.join(ROOT, "dicts")
OUT = os.path.join(HERE, "part1")
HF_CACHE = os.path.join(ROOT, "hf_cache")  # C: is nearly full, so new models go to D:
os.environ.setdefault("HF_HOME", HF_CACHE)  # all caches on D:, C: is nearly full (the xet download cache included)
PAIRS = ["fr", "es", "de"]
LANG_NAME = {"fr": "French", "es": "Spanish", "de": "German"}
CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}
DECISION = {"jev": ("https://api.typesafe.ai/v1/systemone", "jev-1.14.0"), "kev": ("http://127.0.0.1:8009/v1/systemone", "kev-latest")}  # same API, hosted or local
SELECTORS = ["first", "random", "noidentity", "freq", "labse", "mlm", "llm", "jev", "kev", "learned", "oracle"]


def norm(w):
    return "".join(c for c in unicodedata.normalize("NFD", w.lower()) if unicodedata.category(c) != "Mn")


def word_set(sentence):
    return set(norm(x) for x in re.findall(r"\w+", sentence, flags=re.UNICODE))


def read_split(lang, split):
    rows = []
    with open(os.path.join(DATA, lang, f"{split}.txt"), encoding="utf-8") as f:
        for line in f:
            t = line.split("\t")
            if len(t) >= 8:
                rows.append((t[0], t[3]))
    return rows


def load_dict(tgt):
    """Same parsing as load_code_switch in the training script, so candidate order is identical."""
    d = collections.defaultdict(list)
    with open(os.path.join(DICTS, f"en_{tgt}.tsv"), encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 2:
                continue
            d[p[0].replace(".", "")].append(" ".join(p[1:]).replace(".", "").lower())
    return d


def is_gold(cand, gold_words):
    return all(norm(part) in gold_words for part in cand.split())


def build_candidates():
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    os.makedirs(os.path.join(OUT, "cands"), exist_ok=True)
    for split in ["train", "eval"]:
        en = read_split("en", split)
        docs = {}
        for (sid, text), doc in zip(en, nlp.pipe([t for _, t in en], batch_size=256)):
            docs[sid] = (text, [t.orth_ for t in doc], [t.pos_ for t in doc])
        for tgt in PAIRS:
            d = load_dict(tgt)
            par = {sid: word_set(txt) for sid, txt in read_split(tgt, split)}
            items = {}
            for sid, (text, toks, pos) in docs.items():
                gw = par.get(sid)
                for i, w in enumerate(toks):
                    cands = list(dict.fromkeys(d.get(w.lower(), [])))
                    if len(cands) < 2:
                        continue
                    key = (text, i)
                    if key not in items:
                        items[key] = {"text": text, "idx": i, "word": w.lower(), "pos": pos[i], "tokens": toks,
                                      "cands": cands, "gold": None}
                    if gw is not None:
                        g = [c for c in cands if is_gold(c, gw)]
                        prev = items[key]["gold"] or []
                        items[key]["gold"] = list(dict.fromkeys(prev + g))
            items = list(items.values())
            with open(os.path.join(OUT, "cands", f"en_{tgt}_{split}.json"), "w", encoding="utf-8") as f:
                json.dump(items, f, ensure_ascii=False)
            ng = sum(1 for x in items if x["gold"])
            print(f"en-{tgt} {split}: {len(items)} ambiguous items, {sum(1 for x in items if x['gold'] is not None)} with a parallel sentence, {ng} with a gold word")


def load_items(tgt, split):
    with open(os.path.join(OUT, "cands", f"en_{tgt}_{split}.json"), encoding="utf-8") as f:
        return json.load(f)


def non_identity(item):
    keep = [c for c in item["cands"] if norm(c) != norm(item["word"])]
    return keep or item["cands"]


def target_counts(tgt):
    c = collections.Counter()
    for _, txt in read_split(tgt, "train"):
        c.update(norm(x) for x in re.findall(r"\w+", txt, flags=re.UNICODE))
    return c


def cand_count(cand, counts):
    return min(counts[norm(p)] for p in cand.split())


def score_freq(items, tgt):
    counts = target_counts(tgt)
    out = []
    for it in items:
        order = sorted(range(len(it["cands"])), key=lambda i: (-cand_count(it["cands"][i], counts), norm(it["cands"][i]) == norm(it["word"]), i))
        out.append(it["cands"][order[0]])
    return out


def switched_sentence(it, cand):
    toks = list(it["tokens"])
    toks[it["idx"]] = cand
    return " ".join(toks)


def score_labse(items, tgt):
    import torch
    from transformers import AutoModel, AutoTokenizer
    name = "sentence-transformers/LaBSE"
    tok = AutoTokenizer.from_pretrained(name, cache_dir=HF_CACHE)
    model = AutoModel.from_pretrained(name, cache_dir=HF_CACHE, torch_dtype=torch.float16).cuda().eval()

    def encode(texts):
        vecs = {}
        ordered = sorted(set(texts), key=len)
        for i in range(0, len(ordered), 256):
            b = ordered[i:i + 256]
            enc = tok(b, padding=True, truncation=True, max_length=64, return_tensors="pt").to("cuda")
            with torch.no_grad():
                h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).float().cpu()
            for t, x in zip(b, v):
                vecs[t] = x
        return vecs

    sents = []
    for it in items:
        sents.append(it["text"])
        sents += [switched_sentence(it, c) for c in non_identity(it)]
    vecs = encode(sents)
    out = []
    for it in items:
        o = vecs[it["text"]]
        cs = non_identity(it)
        scores = [float(o @ vecs[switched_sentence(it, c)]) for c in cs]
        out.append(cs[max(range(len(cs)), key=lambda i: scores[i])])
    return out


def score_mlm(items, tgt):
    """Pseudo-likelihood of a candidate in the English context: mean log-probability of its subwords at masked positions."""
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
    model = AutoModelForMaskedLM.from_pretrained("xlm-roberta-base", torch_dtype=torch.float16).cuda().eval()
    cand_ids = {}
    for it in items:
        for c in non_identity(it):
            if c not in cand_ids:
                cand_ids[c] = tok(c, add_special_tokens=False)["input_ids"]
    jobs = collections.defaultdict(list)  # (item index, k) -> candidates
    for n, it in enumerate(items):
        for c in non_identity(it):
            jobs[(n, len(cand_ids[c]))].append(c)
    keys = sorted(jobs, key=lambda k: len(items[k[0]]["text"]))
    scores = collections.defaultdict(dict)
    for s in range(0, len(keys), 16):  # full-vocabulary logits are 250k wide, so keep the batch small
        batch = keys[s:s + 16]
        texts = []
        for n, k in batch:
            toks = list(items[n]["tokens"])
            toks[items[n]["idx"]] = " ".join([tok.mask_token] * k)
            texts.append(" ".join(toks))
        enc = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
        with torch.no_grad():
            logp = model(**enc).logits.log_softmax(-1)
        for row, (n, k) in enumerate(batch):
            pos = (enc["input_ids"][row] == tok.mask_token_id).nonzero().flatten()
            for c in jobs[(n, k)]:
                ids = cand_ids[c]
                if len(pos) < len(ids) or not ids:
                    scores[n][c] = -1e9
                    continue
                scores[n][c] = float(sum(logp[row, pos[j], ids[j]] for j in range(len(ids))) / len(ids))
    out = []
    for n, it in enumerate(items):
        cs = non_identity(it)
        out.append(cs[max(range(len(cs)), key=lambda i: scores[n][cs[i]])])
    return out


def score_llm(items, tgt, model_name, batch_size, limit=None):
    """Multiple choice: the model reads the sentence and lists of options; the next-token logits rank the option letters."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name, cache_dir=HF_CACHE, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=HF_CACHE, torch_dtype=torch.float16).cuda().eval()
    letters = "ABCDEF"
    letter_ids = [tok(l, add_special_tokens=False)["input_ids"][-1] for l in letters]
    rng = random.Random(0)
    prompts, options = [], []
    for it in items:
        cs = list(non_identity(it))
        rng.shuffle(cs)  # guards against a first-option bias
        opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(cs))
        msg = (f'English sentence: "{it["text"]}"\n'
               f'Which is the best {LANG_NAME[tgt]} translation of the word "{it["word"]}" as it is used in this sentence?\n'
               f"{opts}\nAnswer with the letter only.")
        prompts.append(tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True))
        options.append(cs)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    if limit:
        order = order[:limit]
    out = [None] * len(prompts)
    t0 = time.time()
    for s in range(0, len(order), batch_size):
        batch = order[s:s + batch_size]
        enc = tok([prompts[i] for i in batch], padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        for row, i in enumerate(batch):
            k = len(options[i])
            best = int(logits[row, letter_ids[:k]].argmax())
            out[i] = options[i][best]
        if s % (batch_size * 40) == 0:
            done = s + len(batch)
            print(f"  llm {done}/{len(order)}  {done / (time.time() - t0):.0f} items/s", flush=True)
    return out


def decision_requests(items, tgt, per_request, keep_english=False):
    """One state per sentence and up to per_request choice questions on it.
    By default the options are the real translations only: Kev-0.8B kept English on over half of the words when offered the choice, which removes the code-switching."""
    rng = random.Random(0)  # shuffled options guard against a first-option bias, and this seed keeps a rerun identical
    by_text = collections.defaultdict(list)
    for n, it in enumerate(items):
        by_text[it["text"]].append(n)
    reqs = []
    for text, ns in by_text.items():
        for c in range(0, len(ns), per_request):
            questions, options = {}, {}
            for n in ns[c:c + per_request]:
                it = items[n]
                opts = list(non_identity(it))
                if keep_english:
                    opts = list(it["cands"])
                    if not any(norm(o) == norm(it["word"]) for o in opts):
                        opts.append(it["word"])
                rng.shuffle(opts)
                instr = f'Which {LANG_NAME[tgt]} word best translates the English word "{it["word"]}" as it is used in this sentence?'
                same = [i for i, t in enumerate(it["tokens"]) if t.lower() == it["word"]]
                if len(same) > 1:
                    instr += f" Consider occurrence number {same.index(it['idx']) + 1} of that word."
                questions[f"q{n}"] = {"type": "choice", "instructions": instr,
                                      "criteria": {o: (f'keep the English word "{it["word"]}" unchanged' if norm(o) == norm(it["word"])
                                                       else f'the {LANG_NAME[tgt]} word "{o}"') for o in opts}}
                options[f"q{n}"] = opts
            reqs.append({"id": f"{hashlib.md5(text.encode('utf-8')).hexdigest()}_{c}", "state": text, "questions": questions, "options": options})
    return reqs


def post_decision(url, key, body, tries=8):
    """Backs off on 429 and on server errors; any other HTTP error stops the run, because retrying cannot fix it."""
    import urllib.error, urllib.request
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or attempt == tries - 1:
                raise RuntimeError(f"HTTP {e.code} from {url}: {e.read().decode('utf-8', 'replace')[:400]}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == tries - 1:
                raise RuntimeError(f"no answer from {url}: {e}")
        time.sleep(min(60, 2 ** attempt) * (0.5 + random.random() / 2))


def score_decision(items, tgt, split, sel, args):
    """Asks a Jev-style /v1/systemone API. Every raw answer is saved, so an interrupted run resumes and no choice has to be asked twice."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    url = args.base_url or DECISION[sel][0]
    model = args.decision_model or DECISION[sel][1]
    key = None
    if sel == "jev":
        with open(os.path.join(ROOT, ".jev_key"), encoding="utf-8") as f:
            key = f.read().strip()
    reqs = decision_requests(items, tgt, args.questions_per_request, args.keep_english)
    if args.limit:
        reqs = reqs[:args.limit]
    raw_dir = os.path.join(OUT, "raw", sel)
    os.makedirs(raw_dir, exist_ok=True)
    raw = os.path.join(raw_dir, f"en_{tgt}_{split}{'_keep' if args.keep_english else ''}{'_limit' if args.limit else ''}.jsonl")
    done = {}
    if os.path.exists(raw):
        for line in open(raw, encoding="utf-8"):
            r = json.loads(line)
            done[r["id"]] = r
    todo = [r for r in reqs if r["id"] not in done]
    print(f"  {sel} en-{tgt} {split}: {len(reqs)} requests, {len(reqs) - len(todo)} already saved, model {model}", flush=True)
    lock = threading.Lock()
    t0, sent = time.time(), [0]

    def ask(r):
        body = post_decision(url, key, {"model": model, "state": r["state"], "questions": r["questions"]})
        result = (body.get("data") or {}).get("result") or body
        rec = {"id": r["id"], "model": body.get("model", model), "answers": result["answers"], "usage": result.get("usage")}
        for q, opts in r["options"].items():
            if result["answers"][q]["choice"] not in opts:
                raise RuntimeError(f"answer {result['answers'][q]['choice']!r} is not one of the options for {r['state']!r}")
        with lock:
            with open(raw, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[r["id"]] = rec
            sent[0] += 1
            if sent[0] % 500 == 0:
                print(f"  {sent[0]}/{len(todo)}  {sent[0] / (time.time() - t0):.1f} requests/s", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(ask, todo))
    tokens = sum((done[r["id"]].get("usage") or {}).get("input_tokens", 0) for r in reqs)
    print(f"  input tokens {tokens:,}" + (f", about ${tokens * 0.042 / 1e6:.2f} at $0.042 per million" if sel == "jev" else ""), flush=True)
    out = [None] * len(items)
    for r in reqs:
        for q in r["options"]:
            out[int(q[1:])] = done[r["id"]]["answers"][q]["choice"]
    return out


def learned_features(items, tgt, tok, enc_model, counts):
    import numpy as np, torch
    word = np.zeros((len(items), 768), dtype=np.float32)
    by_text = collections.defaultdict(list)
    for n, it in enumerate(items):
        by_text[it["text"]].append(n)
    texts = sorted(by_text, key=len)
    for s in range(0, len(texts), 128):
        b = texts[s:s + 128]
        toks = [items[by_text[t][0]]["tokens"] for t in b]
        enc = tok(toks, is_split_into_words=True, padding=True, truncation=True, max_length=128, return_tensors="pt")
        wids = [enc.word_ids(i) for i in range(len(b))]
        enc = enc.to("cuda")
        with torch.no_grad():
            h = enc_model(**enc).last_hidden_state.float().cpu().numpy()
        for r, t in enumerate(b):
            first = {}
            for p, w in enumerate(wids[r]):
                if w is not None and w not in first:
                    first[w] = p
            for n in by_text[t]:
                p = first.get(items[n]["idx"])
                if p is not None:
                    word[n] = h[r, p]
    return word


def cand_embeddings(cands, tok, enc_model):
    import torch
    out = {}
    cands = sorted(set(cands), key=len)
    for s in range(0, len(cands), 256):
        b = cands[s:s + 256]
        enc = tok(b, padding=True, truncation=True, max_length=16, return_tensors="pt").to("cuda")
        with torch.no_grad():
            h = enc_model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        v = ((h * m).sum(1) / m.sum(1)).float().cpu().numpy()
        for c, x in zip(b, v):
            out[c] = x
    return out


class Batcher:
    """Turns items into padded candidate tensors of shape (n, 6, features)."""

    def __init__(self, items, word, emb, counts):
        import numpy as np
        self.n = len(items)
        self.x = np.zeros((self.n, 6, 768 * 3 + 2), dtype=np.float32)
        self.mask = np.zeros((self.n, 6), dtype=bool)
        self.y = np.zeros((self.n, 6), dtype=np.float32)
        self.has_gold = np.zeros(self.n, dtype=bool)
        self.identity_flag = []
        for n, it in enumerate(items):
            gold = set(it["gold"] or [])
            for j, c in enumerate(it["cands"][:6]):
                e = emb[c]
                self.x[n, j, :768] = word[n]
                self.x[n, j, 768:1536] = e
                self.x[n, j, 1536:2304] = word[n] * e
                self.x[n, j, 2304] = math.log1p(cand_count(c, counts))
                self.x[n, j, 2305] = float(norm(c) == norm(it["word"]))
                self.mask[n, j] = True
                if c in gold:
                    self.y[n, j] = 1
            if self.y[n].sum() > 0:
                self.y[n] /= self.y[n].sum()
                self.has_gold[n] = True


def train_scorer(b, idxs, epochs=8, seed=0):
    import numpy as np, torch
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(b.x.shape[-1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1)).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    idxs = np.array(idxs)
    rs = np.random.RandomState(seed)
    for _ in range(epochs):
        rs.shuffle(idxs)
        net.train()
        for s in range(0, len(idxs), 64):
            i = idxs[s:s + 64]
            x = torch.tensor(b.x[i]).cuda()
            m = torch.tensor(b.mask[i]).cuda()
            y = torch.tensor(b.y[i]).cuda()
            sc = net(x).squeeze(-1).masked_fill(~m, -1e4)
            loss = -(y * sc.log_softmax(-1)).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def predict(net, b, idxs, items):
    import numpy as np, torch
    out = {}
    idxs = np.array(idxs)
    for s in range(0, len(idxs), 512):
        i = idxs[s:s + 512]
        with torch.no_grad():
            sc = net(torch.tensor(b.x[i]).cuda()).squeeze(-1).masked_fill(~torch.tensor(b.mask[i]).cuda(), -1e4)
        best = sc.argmax(-1).cpu().numpy()
        for n, j in zip(i, best):
            out[int(n)] = items[int(n)]["cands"][int(j)]
    return out


def fold_of(text, k=5):
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % k


def score_learned(tgt, split):
    """Trained on train-split gold only. Train-split choices come from 5-fold cross-fitting, so a sentence is never scored by a model that saw its gold."""
    import numpy as np, torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
    enc = AutoModel.from_pretrained("xlm-roberta-base", torch_dtype=torch.float16).cuda().eval()
    counts = target_counts(tgt)
    tr = load_items(tgt, "train")
    ev = load_items(tgt, split) if split != "train" else None
    all_c = [c for it in tr + (ev or []) for c in it["cands"]]
    emb = cand_embeddings(all_c, tok, enc)
    btr = Batcher(tr, learned_features(tr, tgt, tok, enc, counts), emb, counts)
    labelled = np.where(btr.has_gold)[0]
    if split != "train":
        net = train_scorer(btr, labelled)
        bev = Batcher(ev, learned_features(ev, tgt, tok, enc, counts), emb, counts)
        p = predict(net, bev, list(range(len(ev))), ev)
        return [p[n] for n in range(len(ev))]
    folds = np.array([fold_of(it["text"]) for it in tr])
    out = {}
    for f in range(5):
        net = train_scorer(btr, labelled[folds[labelled] != f], seed=f)
        out.update(predict(net, btr, np.where(folds == f)[0], tr))
    return [out[n] for n in range(len(tr))]


def run_selector(sel, tgt, split, args):
    items = load_items(tgt, split)
    if sel == "first":
        return [it["cands"][0] for it in items]
    if sel == "random":
        rng = random.Random(0)
        return [rng.choice(it["cands"]) for it in items]
    if sel == "noidentity":
        return [non_identity(it)[0] for it in items]
    if sel == "oracle":
        return [it["gold"][0] if it["gold"] else it["cands"][0] for it in items]
    if sel == "freq":
        return score_freq(items, tgt)
    if sel == "labse":
        return score_labse(items, tgt)
    if sel == "mlm":
        return score_mlm(items, tgt)
    if sel == "llm":
        return score_llm(items, tgt, args.llm_model, args.batch_size, args.limit)
    if sel == "learned":
        return score_learned(tgt, split)
    if sel in DECISION:
        return score_decision(items, tgt, split, sel, args)
    raise ValueError(sel)


def choice_path(sel, tgt, split):
    d = os.path.join(OUT, "choices", sel)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"en_{tgt}_{split}.json")


def evaluate(split):
    lines = ["| Selector | Pair | Gold tokens | Accuracy | Content words | Function words | Keeps English |", "|---|---|---|---|---|---|---|"]
    summary = collections.defaultdict(list)
    for sel in SELECTORS:
        for tgt in PAIRS:
            path = choice_path(sel, tgt, split)
            if not os.path.exists(path):
                continue
            items = load_items(tgt, split)
            ch = json.load(open(path, encoding="utf-8"))
            assert len(ch) == len(items), (sel, tgt, len(ch), len(items))
            c = collections.Counter()
            for it, x in zip(items, ch):
                c["all"] += 1
                c["identity"] += norm(x) == norm(it["word"])
                if not it["gold"]:
                    continue
                kind = "content" if it["pos"] in CONTENT_POS else "function"
                c["gold"] += 1; c[kind] += 1
                if x in it["gold"]:
                    c["ok"] += 1; c[kind + "_ok"] += 1
            acc = 100 * c["ok"] / c["gold"]
            summary[sel].append(acc)
            lines.append(f"| {sel} | en-{tgt} | {c['gold']} | {acc:.1f} | {100 * c['content_ok'] / max(c['content'], 1):.1f} | {100 * c['function_ok'] / max(c['function'], 1):.1f} | {100 * c['identity'] / c['all']:.1f} |")
    lines += ["", "| Selector | Mean accuracy over pairs |", "|---|---|"]
    for sel, a in sorted(summary.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        lines.append(f"| {sel} | {sum(a) / len(a):.1f} ({len(a)} pairs) |")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, f"e1_results_{split}.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def export_table(sel):
    d = os.path.join(OUT, "tables", sel)
    os.makedirs(d, exist_ok=True)
    for tgt in PAIRS:
        items = load_items(tgt, "train")
        ch = json.load(open(choice_path(sel, tgt, "train"), encoding="utf-8"))
        assert len(ch) == len(items)
        table = collections.defaultdict(dict)
        changed = 0
        for it, x in zip(items, ch):
            table[it["text"]][str(it["idx"])] = x
            changed += x != it["cands"][0]
        with open(os.path.join(d, f"en_{tgt}.json"), "w", encoding="utf-8") as f:
            json.dump(table, f, ensure_ascii=False)
        print(f"{sel} en-{tgt}: {len(table)} sentences, {len(items)} tokens, differs from first entry on {100 * changed / len(items):.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["candidates", "score", "evaluate", "table"])
    ap.add_argument("--selector", choices=SELECTORS)
    ap.add_argument("--split", default="eval", choices=["train", "eval"])
    ap.add_argument("--pairs", default="fr,es,de")
    ap.add_argument("--llm_model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="score just this many items (llm) or requests (jev, kev) as a trial; no choices file is saved")
    ap.add_argument("--base_url", default=None, help="jev, kev: full URL of the /v1/systemone endpoint")
    ap.add_argument("--decision_model", default=None, help="jev, kev: model id; the default for jev is a pinned version")
    ap.add_argument("--workers", type=int, default=2, help="jev, kev: requests in flight")
    ap.add_argument("--questions_per_request", type=int, default=8, help="jev, kev: choice questions sent together for one sentence")
    ap.add_argument("--keep_english", action="store_true", help="jev, kev: also offer keeping the English word; saved under separate raw files")
    args = ap.parse_args()
    if args.command == "candidates":
        build_candidates()
    elif args.command == "score":
        for tgt in args.pairs.split(","):
            t0 = time.time()
            ch = run_selector(args.selector, tgt, args.split, args)
            print(f"{args.selector} en-{tgt} {args.split}: {len(ch)} items in {time.time() - t0:.0f}s", flush=True)
            if args.limit:
                continue
            with open(choice_path(args.selector, tgt, args.split), "w", encoding="utf-8") as f:
                json.dump(ch, f, ensure_ascii=False)
    elif args.command == "evaluate":
        evaluate(args.split)
    elif args.command == "table":
        export_table(args.selector)


if __name__ == "__main__":
    main()
