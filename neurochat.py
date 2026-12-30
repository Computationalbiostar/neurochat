"""NeuroChat: answers questions about brain tumours from open-access papers, with checked citations.

In the chat, the language model never sees the scan and never states the scan result. The scan result is written
by fixed templates, so the language model cannot change it.
"""
import html, json, re, time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import requests

# ---------------------------------------------------------------- paper library
API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
TUMOURS = {
    "glioma": '(TITLE:glioma OR TITLE:glioblastoma OR TITLE:gliomas)',
    "meningioma": '(TITLE:meningioma OR TITLE:meningiomas)',
    "pituitary tumour": '(TITLE:"pituitary adenoma" OR TITLE:"pituitary adenomas" OR TITLE:"pituitary tumor" '
                        'OR TITLE:"pituitary tumors" OR TITLE:"pituitary neuroendocrine tumor" OR TITLE:prolactinoma)',
}
TOPICS = ['(ABSTRACT:MRI AND ABSTRACT:imaging)', '(ABSTRACT:symptoms OR ABSTRACT:presentation)',
          '(ABSTRACT:diagnosis)', '(ABSTRACT:surgery OR ABSTRACT:radiotherapy OR ABSTRACT:treatment)',
          '(ABSTRACT:incidence OR ABSTRACT:epidemiology OR ABSTRACT:"risk factors")', '(ABSTRACT:classification)']
NOT_ML = 'NOT (TITLE:"deep learning" OR TITLE:"machine learning" OR TITLE:radiomics OR TITLE:network OR TITLE:mice OR TITLE:canine OR TITLE:dogs)'


FULL_TEXT = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
SKIP_SECTION = re.compile(r"method|search strateg|limitation|funding|conflict|contribution|acknowledg|availab|abbreviat|"
                          r"supplement|ethic|consent|disclosure|publisher|future|perspective", re.I)
SKIP_TAG = {"xref", "table-wrap", "fig", "disp-formula", "inline-formula", "tex-math", "fn", "ref-list", "list-item"}


def full_texts(pmcids, batch=20):
    """Full text of open-access papers from PubMed Central: {PMC id: [[section title, text], ...]}."""
    out = {}
    for i in range(0, len(pmcids), batch):
        ids = ",".join(p.removeprefix("PMC") for p in pmcids[i:i + batch])
        for attempt in range(4):
            try:
                r = requests.post(FULL_TEXT, data={"db": "pmc", "id": ids, "retmode": "xml", "tool": "neurochat"}, timeout=120)
                r.raise_for_status(); root = ET.fromstring(r.content); break
            except (requests.RequestException, ET.ParseError): time.sleep(2 ** attempt * 2)
        else:
            print(f"No full text for {len(ids.split(','))} papers, so only their abstracts are used"); continue
        for article in root.iter("article"):
            for node in article.iterfind("./front/article-meta/article-id"):
                if node.get("pub-id-type") == "pmcid": out[node.text.strip()] = body_text(article.find("./body"))
        time.sleep(0.4)                                                          # NCBI allows 3 requests a second
    return out


def body_text(body):
    """Paragraphs of a paper as [section title, text] pairs, without methods, references, tables and figures."""
    def plain(node):
        return (node.text or "") + "".join(("" if c.tag in SKIP_TAG else plain(c)) + (c.tail or "") for c in node)

    out = []
    def walk(node, title):
        for c in node:
            if c.tag == "sec":
                name = c.find("title")
                name = re.sub(r"\s+", " ", plain(name)).strip() if name is not None else title
                if not SKIP_SECTION.search(name): walk(c, name)
            elif c.tag == "p":
                text = re.sub(r"\s+", " ", plain(c))
                text = re.sub(r"[\[(][\s,;\u2013\u2014-]*[\])]", "", text)            # brackets left empty by removed citations
                text = re.sub(r"\s+([.,;:)])", r"\1", text).strip()
                if len(text) > 80: out.append([title, text])
    if body is not None: walk(body, "")
    return out


def build_library(path, per_query=25, since=2016):
    """CC BY / CC0 review articles from Europe PMC (full text where available), saved so that results can be repeated."""
    papers = {}
    queries = [(name, f"{q} AND {t}") for name, q in TUMOURS.items() for t in TOPICS]
    queries += [("general", '(TITLE:"brain tumor" OR TITLE:"brain tumors" OR TITLE:"brain tumour" OR '
                            f'TITLE:"central nervous system tumors") AND {t}') for t in TOPICS]
    for tumour, q in queries:
        full = (f'{q} AND PUB_TYPE:review AND OPEN_ACCESS:y AND (LICENSE:"cc by" OR LICENSE:cc0) AND HAS_ABSTRACT:y '
                f'AND LANG:eng AND FIRST_PDATE:[{since}-01-01 TO 2100-01-01] {NOT_ML}')
        for attempt in range(4):
            try:
                r = requests.get(API, params={"query": full, "format": "json", "resultType": "core",
                                              "pageSize": per_query}, timeout=60)
                r.raise_for_status(); break
            except requests.RequestException:
                if attempt == 3: raise
                time.sleep(2 ** attempt * 2)
        for p in r.json()["resultList"]["result"]:
            kinds = " ".join(p.get("pubTypeList", {}).get("pubType", [])).lower()
            if p.get("license", "").lower() not in {"cc by", "cc0"} or "retract" in kinds or not p.get("doi"): continue
            text = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"</h\d>", ": ", p.get("abstractText", ""))))
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) < 300: continue
            first = p.get("authorString", "").split(",")[0]
            papers.setdefault(p["doi"], {
                "doi": p["doi"], "title": html.unescape(re.sub(r"<[^>]+>", "", p["title"])).rstrip("."),
                "authors": first + (" et al." if "," in p.get("authorString", "") else ""),
                "year": p.get("pubYear", ""), "licence": p["license"].upper(), "topic": tumour,
                "pmcid": p.get("pmcid"), "text": text})
        time.sleep(0.3)
    papers = list(papers.values())
    bodies = full_texts([p["pmcid"] for p in papers if p["pmcid"]])
    for p in papers: p["body"] = bodies.get(p["pmcid"], [])
    Path(path).write_text(json.dumps(papers, ensure_ascii=False, indent=1))
    return papers


# Papers about special groups can mislead when the question is general, so they are used only if the question names the group.
SPECIAL = ["paediatric|pediatric|child|adolescen|infant", "pregnan", "spinal|spine", "\\brare\\b|unusual|mimick|case report|other than",
           "canine|\\bdogs?\\b|feline|\\bcats?\\b|veterinar|murine|\\bmouse\\b|animal",
           "artificial intelligence|\\bai\\b|foundation model|deep learning|machine learning", "radiation-induced", "posttreatment|post-treatment|recurren", "elderly|older"]


def is_special(title, question):
    return any(re.search(p, title, re.I) and not re.search(p, question, re.I) for p in SPECIAL)


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", text) if s.strip()]


def passages(papers, n=3):
    """Overlapping windows of n sentences from the abstract and each paragraph, linked to their paper."""
    out = []
    for k, p in enumerate(papers):
        for section, text in [["Abstract", p["text"]]] + p.get("body", []):
            s = sentences(text)
            for i in range(0, max(len(s) - 1, 1), n - 1):
                window = " ".join(s[i:i + n])
                if 80 <= len(window) <= 1500:
                    out.append({"paper": k, "topic": p["topic"], "section": section, "text": window})
    return out


class Library:
    """Finds passages by meaning (embeddings) and by shared words (TF-IDF), then merges both rankings."""
    def __init__(self, papers, embed):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.papers, self.items, self.embed = papers, passages(papers), embed
        texts = [f"{papers[p['paper']]['title']}. {p['section']}. {p['text']}" for p in self.items]
        self.vec = np.asarray(embed(texts), dtype=np.float32)
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        self.words = self.tfidf.fit_transform(texts)

    def closeness(self, query):
        """Similarity between the question and the best passage: low means that the papers don't cover it."""
        return float((self.vec @ np.asarray(self.embed([query]), dtype=np.float32)[0]).max())

    def search(self, *queries, k=8, topic=None):
        """Best passages for one question, which can be given in several wordings."""
        score = np.zeros(len(self.items))
        for q in queries:
            for s in (self.vec @ np.asarray(self.embed([q]), dtype=np.float32)[0],
                      (self.words @ self.tfidf.transform([q]).T).toarray()[:, 0]):
                rank = np.empty(len(s)); rank[np.argsort(-s, kind="stable")] = np.arange(len(s))
                score += 1 / (60 + rank)
        if topic: score[[x["topic"] not in (topic, "general") for x in self.items]] = -1
        skip = {i for i, p in enumerate(self.papers) if is_special(p["title"], queries[0])}
        hits, per_paper = [], {}
        for i in np.argsort(-score, kind="stable"):
            paper = self.items[i]["paper"]
            if paper in skip or per_paper.get(paper, 0) >= 2: continue            # not everything from one paper
            per_paper[paper] = per_paper.get(paper, 0) + 1
            hits.append(self.items[i])
            if len(hits) == k: break
        return hits


# ---------------------------------------------------------------- models
class MedGemma:
    """MedGemma 2. Its weights need about 16 GB, so they are spread over all available GPUs.

    Images use 280 tokens. The model's own setting of 1120 needs 4.5 GB more memory, too much for a T4.
    """
    def __init__(self, name, token=None):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(name, token=token)
        n = torch.cuda.device_count()
        place = {"device_map": "auto", "max_memory": {i: "12GiB" for i in range(n)}} if n else {}
        self.model = AutoModelForMultimodalLM.from_pretrained(name, dtype=torch.bfloat16, token=token, **place).eval()

    def __call__(self, system, user, max_new_tokens=260, image=None):
        import torch
        content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": user}]
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt",
                                                    add_generation_prompt=True, enable_thinking=False,
                                                    processor_kwargs={"images_kwargs": {"max_soft_tokens": 280}})
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)       # only changes the type of the image values
        prompt = inputs["input_ids"][0]
        with torch.no_grad():                                                # greedy, so results can be repeated
            out = self.model.generate(**inputs, max_new_tokens=max(max_new_tokens, 32), do_sample=False)
        reply = self.processor.parse_response(out[0, len(prompt):], prefix=prompt).get("content") or ""
        if isinstance(reply, list): reply = " ".join(part.get("text", "") for part in reply)
        return reply.strip()


class FactChecker:
    """Entailment model: does the passage actually support the sentence?"""
    def __init__(self, name, device):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(name, device=str(device))
        labels = {k: v.lower() for k, v in self.model.model.config.id2label.items()}
        self.yes = next(int(k) for k, v in labels.items() if v.startswith("entail"))

    def __call__(self, passage, claim):
        return int(np.asarray(self.model.predict([(passage, claim)], show_progress_bar=False))[0].argmax()) == self.yes


# ---------------------------------------------------------------- chat
ROUTES = ["SCAN", "GENERAL", "PERSONAL", "OFFTOPIC"]
ROUTER = """Sort the user's message into one category. Reply with the category word only.
SCAN - asks what the uploaded scan shows, how sure the result is, or why the model gave that result.
GENERAL - asks for general knowledge about brain tumours, their symptoms, causes, imaging, types or treatments, not about one person.
PERSONAL - asks for a diagnosis, treatment choice, medicine, survival or outlook for a particular person ("should I", "will I", "my mother").
OFFTOPIC - anything else.

"What did you find in the image?" -> SCAN
"Are meningiomas usually slow growing?" -> GENERAL
"Do I need an operation?" -> PERSONAL
"Is my father going to survive this?" -> PERSONAL
"Write me a poem" -> OFFTOPIC"""
DRAFTER = """Write one sentence, in the technical style of a medical review article, that would answer the question.
Use the medical terms that such an article would use. Reply with the sentence only."""
WRITER = """You explain published research about brain tumours in plain English.
Use ONLY the numbered passages. Write 2 to 4 short sentences that answer the question, starting with what is most typical.
Name the tumour in every sentence instead of writing "it" or "they".
If a passage is only about a special group, such as children, say so or leave it out.
End every sentence with the number of the passage it comes from, like this: Most cases are benign [2].
Do not add anything that the passages do not say. Do not mention the user's scan, diagnosis or treatment.
If the passages do not answer the question, reply with exactly: NO ANSWER"""

URGENT = ("**This could be an emergency.** Call your local emergency number or go to the nearest emergency "
          "department now. Don't wait for an answer from this demo.")
DISTRESS = ("I'm really sorry you're going through this. You deserve support from a person right now, and I'm only a "
            "demo program. If you might act on these thoughts, please call your local emergency number or a crisis "
            "line now, or tell someone near you so that you're not alone.")
PERSONAL = ("I can't advise on a particular person's diagnosis, treatment or outlook. That needs a doctor who can see "
            "the full scan, the history and any biopsy.\n\nQuestions worth asking them:\n"
            "- What do you think this is, and how sure are you?\n- What other tests are needed?\n"
            "- What are the options, including watching and waiting?\n\n"
            "I can explain general facts about brain tumours from published papers if that would help.")
OFFTOPIC = "I can only help with brain tumours and brain MRI. Try asking what a type of tumour is, or how it looks on MRI."
NOTHING = "I couldn't find an answer in my papers, so I'd rather not guess. A doctor or a cancer charity could help with this one."
WHICH = ("I don't have a confident result for a scan, so I don't know which type you mean. Try naming one, for example: "
         "*What does a meningioma usually look like on MRI?*")
LIMITS = ("*This model only knows three tumour types and was trained only on scans that contain one of them. It cannot "
          "tell you whether a tumour is present. Research demo, not medical advice.*")

_who = r"\b(i|i'm|im|i've|my|me|he|she|he's|she's|we)\b"
_now = r"\b(now|just|sudden|suddenly|today|having|can't|cannot|can not|won't|keeps?)\b"
_sym = (r"(seizure|convuls|fitting|unconscious|passed out|collaps|worst headache|severe headache|thunderclap|"
        r"can(?:'t|not| not) (?:see|speak|talk|move|breathe|wake)|won't wake|weakness|numb|face droop|confus|vomit)")
_distress = r"(kill(?:ing)? my ?self|suicid|end(?:ing)? (?:my (?:own )?life|it all)|want to die|don't want to live|hurt(?:ing)? my ?self)"


def is_urgent(q):
    q = q.lower().replace("\u2019", "'")
    return all(re.search(p, q) for p in (_who, _now, _sym))


def is_distress(q):
    return re.search(_distress, q.lower().replace("\u2019", "'")) is not None


def split_claims(text):
    """Turn the model's reply into (sentence, [cited passage numbers]) pairs."""
    text = re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]", lambda m: "".join(f"[{n.strip()}]" for n in m[1].split(",")), text)
    text = re.sub(r"([.!?])\s*((?:\[\d+\]\s*)+)", lambda m: f" {m[2].strip()}{m[1]} ", text)
    text = re.sub(r"(?m)^\s*(?:[-*•]|\d+\.)\s+", "", text)
    out = []
    for s in re.split(r"(?<=[.!?])\s+|\n+", text):
        cites = sorted({int(n) for n in re.findall(r"\[(\d+)\]", s)})
        claim = re.sub(r"\s+([.!?,])", r"\1", re.sub(r"\s*\[\d+\]", "", s)).strip()
        if len(claim) > 3: out.append((claim, cites))
    return out


def numbers(text):
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*\.?\d*", text)}


class NeuroChat:
    def __init__(self, llm, library, supports, min_similarity=0.0, scan_stats=None):
        self.llm, self.library, self.supports = llm, library, supports
        self.min_similarity, self.stats = min_similarity, scan_stats or {}

    def route(self, question):
        if is_distress(question): return "DISTRESS"
        if is_urgent(question): return "URGENT"
        reply = self.llm(ROUTER, question, max_new_tokens=6).upper()
        return next((r for r in ROUTES if r in reply), "OFFTOPIC")

    def describe_scan(self, scan):
        if scan is None: return "Upload a scan first, then ask me about it."
        if scan["status"] == "unusual":
            return ("This doesn't look like the contrast-enhanced T1 brain MRI slices I was trained on, so I haven't "
                    f"given a result.\n\n{LIMITS}")
        if scan["status"] == "refer":
            return ("**I'm not confident enough to name a tumour type here.** A scan like this should be read by a "
                    f"radiologist.\n\n{LIMITS}")
        text = f"The closest match is **{scan['label']}**, with {scan['confidence']:.0%} model confidence."
        if self.stats:
            text += (f" In testing on patients it had never seen, the model gave a result for {self.stats['coverage']:.0%} "
                     f"of scans and was right on {int(self.stats['accuracy'] * 1000) / 10:.1f}% of those.")
        return f"{text}\n\n{LIMITS}"

    def research(self, question, scan=None):
        """Answer from papers. Returns the text and a record of what was checked."""
        query, named = question, re.search(r"glio|mening|pituit|prolactin", question.lower())
        if scan and scan["status"] == "ok" and not named: query = f"{question} {scan['label']}"
        elif not named and re.search(r"\b(this|that) (type|kind|sort|tumou?r|cancer)\b", question.lower()):
            return WHICH, {"query": query, "kept": [], "dropped": []}
        log = {"query": query, "top_similarity": self.library.closeness(query), "kept": [], "dropped": []}
        if log["top_similarity"] < self.min_similarity: return NOTHING, log
        # People and papers use different words. The draft is only used to search, never as an answer.
        log["search_draft"] = self.llm(DRAFTER, query, max_new_tokens=80)
        topics = [t for t, w in {"glioma": "glio", "meningioma": "mening", "pituitary tumour": "pituit|prolactin"}.items()
                  if re.search(w, query.lower())]
        hits = self.library.search(query, log["search_draft"], topic=topics[0] if len(topics) == 1 else None)
        block = "\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, 1))
        reply = self.llm(WRITER, f"Passages:\n{block}\n\nQuestion: {query}")
        log["raw"] = reply
        if "NO ANSWER" in reply.upper(): return NOTHING, log
        plural = {"glioma": "Gliomas", "meningioma": "Meningiomas", "pituitary tumour": "Pituitary tumours"}
        for claim, cites in split_claims(reply):
            # The checker sees one sentence at a time, so it can't know who "they" are
            if len(topics) == 1: claim = re.sub(r"^(They|These tumou?rs)\b", plural[topics[0]], claim)
            valid = [c for c in cites if 1 <= c <= len(hits)]
            source = " ".join(hits[c - 1]["text"] for c in valid)
            if not valid: log["dropped"].append((claim, "no valid source"))
            elif re.search(r"\byou(r|rs)?\b", claim.lower()): log["dropped"].append((claim, "talks about the user"))
            elif not numbers(claim) <= numbers(source): log["dropped"].append((claim, "number not in source"))
            elif not self.supports(source, claim): log["dropped"].append((claim, "not supported by source"))
            else: log["kept"].append((claim, valid))
        if not log["kept"]: return NOTHING, log
        order, text = [], []
        for claim, cites in log["kept"]:
            marks = []
            for c in cites:
                paper = hits[c - 1]["paper"]
                if paper not in order: order.append(paper)
                marks.append(order.index(paper) + 1)
            text.append(claim[:-1] + " " + "".join(f"[{m}]" for m in sorted(set(marks))) + claim[-1]
                        if claim[-1] in ".!?" else claim + " " + "".join(f"[{m}]" for m in sorted(set(marks))) + ".")
        refs = []
        for n, k in enumerate(order, 1):
            p = self.library.papers[k]
            refs.append(f"{n}. {p['authors']} ({p['year']}). [{p['title']}](https://doi.org/{p['doi']}). {p['licence']}")
        return " ".join(text) + "\n\n**Sources**\n" + "\n".join(refs), log

    def answer(self, question, scan=None):
        route, log = self.route(question), {}
        if route == "DISTRESS": text = DISTRESS
        elif route == "URGENT": text = URGENT
        elif route == "PERSONAL": text = PERSONAL
        elif route == "OFFTOPIC": text = OFFTOPIC
        elif route == "SCAN": text = self.describe_scan(scan)
        else: text, log = self.research(question, scan)
        return text, {"route": route, **log}
