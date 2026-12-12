from classify import *

cases=read("cases.csv")
gold={r["case_id"]:r for r in read("gold.csv")}
assert len(cases)==len(gold)==159
assert {r["L2"] for r in gold.values()}==set(parents)
with open("taxonomy.csv",encoding="utf8",newline="") as f:
    flat=list(csv.DictReader(f))
assert len(flat)==len(parents)
assert {r["L2"] for r in flat}==set(parents)
for r in flat:
    assert all(x.strip() for x in r.values())
    assert parents[r["L2"]]==r["L1"]
    g=taxonomy[r["L1"]]
    assert (r["L1_definition"],r["L2_definition"])==(g["definition"],g["drivers"][r["L2"]])
assert len({(r["subject"],r["description"]) for r in cases})==159
calls=[]
def fake(body):
    calls.append(body)
    assert json.loads(body["input"])=={k:row[k] for k in ["subject","description"]}
    assert json.dumps(taxonomy) in body["instructions"]
    answer={"L2":expected["L2"],"evidence":"mock",
            "question":"Which task?" if expected["L1"]=="Needs clarification" else ""}
    return {"status":"completed","output":[{"content":[{"type":"output_text","text":json.dumps(answer)}]}]}
results=[]
for row in cases:
    expected=gold[row["case_id"]]
    p=classify(row,"mock",fake)
    assert p["L1"]==expected["L1"]
    results.append(p)
assert len(calls)==159
print("Offline checks passed. Scoring fixture with one intentional L2 error:")
results[0]["L2"]="wrong"
score(results)
from local import predict
class FakeLocal:
    def tokenize(self, data, special):
        assert special and json.dumps(taxonomy) in data.decode()
        return [0]
    def n_ctx(self):
        return 4096
    def __call__(self, prompt, **kwargs):
        assert kwargs["grammar"]=="test"
        return {"choices":[{"text":gold[row["case_id"]]["L2"]}]}
for row in cases:
    out=predict(row,FakeLocal(),"test")
    assert out["L1"]==gold[row["case_id"]]["L1"]
    assert out["review"]==(out["L1"]=="Needs clarification")
print("Local adapter passed with simulated labels")
