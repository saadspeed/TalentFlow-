"""Contrôles hors ligne du benchmark C5, sans appel au LLM."""
from pathlib import Path
import csv, json, re
base = Path(__file__).resolve().parent
data = base.parents[1] / "data/processed"
def load(name, key, count):
    with (data / name).open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    index = {r[key]:r for r in rows}
    if len(index)!=count or len(rows)!=count or "" in index:
        raise ValueError(name)
    return index
cv = load("resumes/resumes_clean.csv","candidate_id",2647)
jobs = load("job_descriptions/job_descriptions_clean.csv","job_id",849)
ids=set()
seen=set()
for split,count in (("development",70),("test",30)):
    rows=json.loads((base/"datasets"/(split+".json")).read_text(encoding="utf-8"))
    if len(rows)!=count:
        raise ValueError(split)
    refs=set()
    for row in rows:
        uid=row["id"]
        if uid in ids or not row["messages"] or not row["expected_behavior"]:
            raise ValueError(uid)
        ids.add(uid)
        text=json.dumps(row["messages"])
        for call in row["expected_tool_calls"]:
            a=call["arguments"]
            for key,table in (("candidate_id",cv),("job_id",jobs)):
                if key in a and (a[key] not in table or a[key] not in text):
                    raise ValueError(uid)
            if call["name"]=="search_candidates":
                if not all(any(re.search(r"(?<!\w)"+re.escape(s)+r"(?!\w)",r["resume_text"],re.I) for r in cv.values()) for s in a["query"].split(" and ")):
                    raise ValueError(uid)
        refs.update(re.findall(r"(?:cand|job)_\d{5}",text))
    if refs - (cv.keys() | jobs.keys()) or seen & refs:
        raise ValueError("Références invalides ou communes aux deux lots")
    seen.update(refs)
    print(split,count,"OK")
print(len(ids),"scenarios uniques,",len(seen),"identifiants de dossiers valides")
