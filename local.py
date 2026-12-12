"""Local CPU classifier. No HTTP requests or API key."""
import argparse
import csv
import sys
from pathlib import Path
from classify import request_body, read, parents

MODEL = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

def predict(row, llm, grammar):
    body = request_body(row, "local")
    prompt = ("<|im_start|>system\n" + body["instructions"].split("Return the unique")[0]
              + "Return only the exact L2 name. For vague cases use Insufficient detail. "
              "For competing requests use Ambiguous request. For a clear task outside "
              "the taxonomy use Unmapped technical issue. Prefer the failing operation.\n"
              + body["instructions"].split("Taxonomy follows.\n")[-1]
              + "<|im_end|>\n<|im_start|>user\n"
              + body["input"].replace("<|", "< |")
              + "<|im_end|>\n<|im_start|>assistant\n")
    if len(llm.tokenize(prompt.encode(), special=True)) + 32 > llm.n_ctx():
        raise ValueError("Case exceeds local context budget: "+row["case_id"])
    result = llm(prompt, grammar=grammar, temperature=0, max_tokens=32)
    label = result["choices"][0]["text"].strip()
    area = parents[label]
    return dict(case_id=row["case_id"], L1=area, L2=label, review=area=="Needs clarification")

def main():
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit",type=int)
    parser.add_argument("--output", default="local_predictions.csv")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    if not Path(args.model).is_file():
        parser.error("Download the GGUF model first. See README.md")
    sys.path.insert(0,str(Path(__file__).resolve().parent/".local_runtime"))
    from llama_cpp import Llama, LlamaGrammar
    grammar = LlamaGrammar.from_string("root ::= " + " | ".join(map(json.dumps,parents)), verbose=False)
    llm = Llama(model_path=args.model,n_ctx=4096,n_batch=128,n_threads=4,n_gpu_layers=0,verbose=False)
    rows = read("cases.csv")[:args.limit]
    with open(args.output,"x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["case_id","L1","L2","review"])
        writer.writeheader()
        for row in rows:
            print(row["case_id"],flush=True)
            writer.writerow(predict(row,llm,grammar))
            f.flush()

if __name__=="__main__":
    main()
