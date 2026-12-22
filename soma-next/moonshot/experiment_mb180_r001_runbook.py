"""MB180 r001. Online CI routing with an exact token-prefix cache under scan traffic.

No model calls in fixture construction. An answer requires an actual greedy stop
and a single valid code. Only the evaluator sees the generated category label.
"""
import argparse
from collections import Counter, OrderedDict
from copy import deepcopy
import hashlib
import json
import math
import random
import re
import statistics
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
SEED, REPS, CAP = 180001, 3, 8
SLOTS, LIMIT = 2, 256 * 2**20
ARMS = ("full","split","lru","second","lexical")
# Each runbook entry has a short operational definition and allocation boundary.
# Tickets below are separate natural descriptions, never pasted into the runbook.
DESK = [
("Compiler failure", "Compiler diagnostics, type inference, borrow checker and language syntax errors in application source. A source file and line identify the failing construct.",
 "Check language version and the first diagnostic. Resolve parse errors before investigating later cascading messages. Keep a small reproducer with the package version.",
 "Exclude an unavailable compiler executable or exhausted machine resources."),
("Unit test failure", "Failed assertions, unexpected return values, snapshot mismatches and intermittent tests in the package test runner.",
 "Record the seed and expected versus observed result. Repeat the failing test in isolation with the same runtime options and compare with the last passing revision.",
 "Exclude browser automation, load tests and formatting checks."),
("Dependency resolution", "Package manager failures during dependency installation, incompatible version requirements and stale lock files. The package index can be reached.",
 "Identify the smallest set of conflicting version constraints and compare the checked-in lock file with the requested dependency tree. Preserve registry mirrors.",
 "Exclude connection timeouts and missing access permissions."),
("Code style", "Formatting, whitespace, static lint and style rules such as unused imports. A linter or formatter reports a rule or a suggested text change.",
 "Capture the formatter version and rule identifier. Compare the configured language edition and local settings with the repository checks before applying changes.",
 "Exclude fatal syntax and type errors which stop compilation."),
("Capacity and quota", "Disk full, memory exhaustion, worker eviction, workspace quota limits and process termination due to insufficient memory.",
 "Check peak resource counters, free bytes and the reason reported by the scheduler. Separate a leaking build step from an undersized worker allocation.",
 "Exclude jobs waiting in the scheduling queue without an assigned worker."),
("Network transport", "DNS resolution, connection timeouts, unreachable upstream servers and temporary network outages contacting external hosts.",
 "Record destination and error class. Compare requests from another worker pool to separate an external outage from a local connectivity issue.",
 "Exclude expired certificates, invalid credentials and application errors after a connection succeeds."),
("Worker scheduling", "Pending jobs, unavailable build agents, unmatched runner tags and unsatisfied machine labels before execution starts.",
 "Compare requested machine labels with the registered worker inventory and inspect queue age. Confirm whether a compatible worker is online and accepting work.",
 "Exclude jobs that began executing and were later stopped."),
("Build artifact transfer", "A build output is missing during publication, archive upload, archive download, retention or handoff from another job.",
 "Trace the producer job, archive name, inclusion pattern and retention period. Check the expected file list against the archive downloaded by the consumer.",
 "Exclude publication failures caused by remote service availability."),
("Runtime compatibility", "Wrong interpreter version, unsupported runtime features, missing compiler executable or missing tools in a build image.",
 "Inspect the selected runner image and installed tool versions. Compare the binary search path and toolchain manifest with the last working environment.",
 "Exclude application source defects detected by a functioning compiler."),
("Performance budget", "Benchmark regression, latency percentile, throughput or executable size exceeding a performance budget threshold.",
 "Inspect baseline measurements on a matching machine and compare multiple samples. Check whether a change in input size or machine load explains the delta.",
 "Exclude build agents that have run out of disk or memory."),
("Documentation", "Documentation generation, missing API references, invalid internal links, broken examples in a manual or a failed site build.",
 "Locate the affected page or generated symbol. Check the documentation tool version and whether the linked anchor still exists after recent edits.",
 "Exclude normal compilation failures in the application itself."),
("Browser automation", "End-to-end UI checks, browser launch, page navigation, screenshot comparisons and element selection in a headless browser.",
 "Look at the test trace, screen capture and browser version. Check whether the requested element became visible and whether the page had completed navigation.",
 "Exclude assertions from isolated library tests without an interactive page."),
]
TICKETS = [
("Compiler error: expected a string but found an integer in the new function.",
 "The build stops at a mismatched closing brace in our module.",
 "Rust rejects a borrow after the value has moved.",
 "The source now fails type checking on the return expression."),
("Unit test failed because the list returned three items instead of two.",
 "One assertion randomly fails when the package suite runs in parallel.",
 "The stored snapshot disagrees with the serialized value in a library test.",
 "The parser spec is red: actual false, expected true."),
("The dependency solver cannot choose a common version of the logging package.",
 "Installing packages with a frozen lock file says the manifest has changed.",
 "Two libraries require incompatible ranges for the same crate.",
 "Updating the package graph ended with a version conflict."),
("Formatter check demands another blank line after the imports.",
 "Lint rejects an unused variable even though the library builds.",
 "The style check objects to trailing spaces in a new file.",
 "Precommit wants the imports sorted before merge."),
("Worker ran out of disk space writing intermediates.",
 "The build process was killed by the memory limit.",
 "No space left on device while creating temporary files.",
 "The scheduler evicted our running job for exceeding its RAM allowance."),
("Connection timed out contacting the upstream mirror.",
 "The agent cannot resolve the host name of the package server.",
 "The destination is unreachable from the build subnet.",
 "DNS lookup failed before any requests reached the service."),
("Job pending: no runner matches the requested tags.",
 "Queue age is rising because every compatible agent is offline.",
 "A task has never started since we changed its machine label.",
 "The scheduler cannot find a free build agent for this architecture."),
("The release archive is empty even though the producer succeeded.",
 "Build artifact upload skipped all files because the glob matched nothing.",
 "Downstream cannot download the expired bundle from the previous stage.",
 "The publication step cannot locate the binary made by the last job."),
("The image does not contain the required interpreter executable.",
 "This runtime is too old for the requested language feature.",
 "The compiler command cannot be found on the new worker image.",
 "Installed toolchain is two major releases behind the minimum requirement."),
("Benchmark regression exceeds the allowed latency threshold.",
 "The latest build handles fewer requests per second than the baseline.",
 "Binary size has exceeded our release budget.",
 "The p99 load test is slower than the agreed limit."),
("Documentation generator failed to link a renamed API symbol.",
 "The manual contains a link pointing to a removed heading.",
 "An example in the tutorial no longer renders on our docs site.",
 "The reference guide failed to build after a page was moved."),
("The headless browser screenshot differs on the checkout page.",
 "UI automation cannot find the submit button in the rendered page.",
 "The browser never launches during the end-to-end suite.",
 "The page navigation test keeps waiting for a visible menu."),
]
CODES = "ABCDEFGHIJKL"
GATE = ("Measured scope only. Require complete token streams including stops identical to full "
        "for split, LRU and second every repetition, full stable, all responses well formed and "
        "at least 58/72 correct. On scan require second faster than full and LRU on all three "
        "runs with median paired speedups >=1.20 and >=1.10 respectively. Require aggregate "
        "median paired speedup over full >=1.05. Separately veto general picking if a trace "
        "regresses by >10% versus full or the CPU router dominates measured latency and quality.")


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def wire(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def runbook(seed,tenant,rev):
    rng = random.Random(f"{seed}.{tenant}")
    perm = rng.sample(range(len(DESK)),len(DESK))
    queues = {idx:CODES[(j+rev)%len(CODES)] for j,idx in enumerate(perm)}
    entries = [(queues[i],*DESK[i]) for i in range(len(DESK))]
    rng.shuffle(entries)
    return dict(tenant=tenant,revision=rev,entries=entries),queues


def bank(seed):
    traces = dict(scan=[t for i in range(8) for t in ("atlas","birch",f"visitor{i}")],
                  shift=["cove","delta"]*6+["elm","fern"]*6,
                  rotate=["grove","hill","iris"]*8)
    result = {}
    for label,tenants in traces.items():
        rng = random.Random(f"work.{seed}.{label}")
        categories = rng.sample(range(12),12)+rng.sample(range(12),12)
        # Invalidate one hot tenant halfway through scan, the rotating set and
        # the first shifted working set. Same title and tenant, remapped codes.
        changes = {"atlas":12,"cove":6,"grove":12}
        seen = Counter()
        rows = []
        for i,(tenant,index) in enumerate(zip(tenants,categories,strict=True)):
            book,queues = runbook(seed,tenant,int(i>=changes.get(tenant,100)))
            text = TICKETS[index][(seen[index]+rng_offset(seed,label,index))%4]
            seen[index] += 1
            issue = f"CI ticket {rng.randrange(10000000,99999999)}: {text}"
            rows.append((dict(book=book,issue=issue),queues[index]))
        result[label]=rows
    return result


def rng_offset(seed,label,index):
    return random.Random(f"{seed}.{label}.{index}").randrange(4)


def render(book):
    guide = [f"CI support runbook for {book['tenant']}. You route a single incident.",
             "Classify the user's report by its root symptom. Use the queue assigned below.",
             "Return only one capital letter from A through L. No prose, no punctuation."]
    for code,name,what,how,boundary in book["entries"]:
        guide.append(f"Queue {code} — {name}\nScope: {what}\nProcedure: {how}\nBoundary: {boundary}")
    # A late epoch marker cannot safely key earlier changed content on its own.
    return "\n\n".join(guide)+f"\n\nRunbook revision {book['revision']}. Answer with only the queue letter."


def lexical(public):
    # Training-free TF-IDF over public entry title and positive scope.
    def words(text):
        return Counter(re.findall("[a-z]{3,}",text.lower()))
    docs = {code:words(name+" "+what) for code,name,what,*_ in public["book"]["entries"]}
    df = Counter(t for d in docs.values() for t in d)
    def vector(counts):
        v = {k:x*math.log((len(docs)+1)/(1+df[k])) for k,x in counts.items()}
        scale = math.sqrt(sum(x*x for x in v.values())) or 1.
        return {k:x/scale for k,x in v.items()}
    query = vector(words(public["issue"]))
    def dot(k):
        return sum(x*query.get(t,0.) for t,x in vector(docs[k]).items())
    return max(sorted(docs),key=dot)


class Store:
    """Bound both KV payload bytes and entry count. Retain at most 16 miss digests."""
    def __init__(self,mode):
        self.mode = mode
        self.kv = OrderedDict()
        self.recent = OrderedDict()
        self.bytes = 0

    def fetch(self,key):
        if key not in self.kv:
            return None
        self.kv.move_to_end(key)
        return deepcopy(self.kv[key][0])

    def insert(self,key,state,nbytes):
        if self.mode=="second" and key not in self.recent:
            self.recent[key]=None
            if len(self.recent)>16:
                self.recent.popitem(last=False)
            return False
        if nbytes>LIMIT:
            return False
        while self.kv and (len(self.kv)>=SLOTS or self.bytes+nbytes>LIMIT):
            self.bytes -= self.kv.popitem(last=False)[1][1]
        self.kv[key]=(state,nbytes)
        self.bytes+=nbytes
        return True


def prefix_key(ids):
    # A worker owns one immutable model, tokenizer, dtype and positional policy.
    return sha(wire(ids))


def kv_size(state):
    return sum(t.untyped_storage().nbytes() for layer in state.layers for t in (layer.keys,layer.values))


def parsed(text,stopped):
    return text if stopped and re.fullmatch("[A-L]",text) else None


def generate(model,ids,cut,store,stops,cap):
    import torch
    x = torch.tensor([ids],device=model.device)
    info = dict(hit=False,admitted=False,cut=cut,retained=0)
    def step(chunk,cache=None):
        return model(input_ids=chunk,past_key_values=cache,use_cache=True,logits_to_keep=1)
    if store.mode=="full":
        out = step(x)
    else:
        state = None
        key = None
        if store.mode!="split":
            key = prefix_key(ids[:cut])
            state = store.fetch(key)
            info.update(hit=state is not None,prefix_sha=key)
        if state is None:
            state = step(x[:,:cut]).past_key_values
            if key is not None:
                size = kv_size(state)
                info["entry_bytes"]=size
                if store.insert(key,state,size):
                    state = store.fetch(key)
                    info["admitted"]=True
        check(state.get_seq_length()==cut,"prefix cache length")
        out = step(x[:,cut:],state)
    info.update(retained=store.bytes,prefill_tokens=len(ids)-(cut if info["hit"] else 0))
    answer = []
    for _ in range(cap):
        token = out.logits[0,-1].argmax().item()
        answer.append(token)
        if token in stops or len(answer)==cap:
            break
        out = step(torch.tensor([[token]],device=model.device),out.past_key_values)
    return dict(info,ids=answer,stopped=answer[-1] in stops)


class Service:
    def __init__(self,model,tok,mode):
        self.model,self.tok,self.store = model,tok,Store(mode)
        self.stop = model.generation_config.eos_token_id
        self.stop = set(self.stop if isinstance(self.stop,list) else [self.stop])
        self.boundary = tok.convert_tokens_to_ids("<|im_end|>")
        check(self.boundary in self.stop,"chat boundary does not terminate messages")

    def answer(self,public):
        if self.store.mode=="lexical":
            return dict(text=lexical(public),stopped=True)
        messages = [dict(role="system",content=render(public["book"])),dict(role="user",content=public["issue"])]
        text = self.tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        ids = self.tok.encode(text,add_special_tokens=False)
        cut = ids.index(self.boundary)+1
        check(ids.count(self.boundary)==2 and 1<cut<len(ids)<4096,"unexpected chat template")
        raw = generate(self.model,ids,cut,self.store,self.stop,CAP)
        content = raw["ids"][:-1] if raw["stopped"] else raw["ids"]
        return dict(raw,prompt_tokens=len(ids),prompt_bytes=len(text.encode()),
                    text=self.tok.decode(content,skip_special_tokens=False))


def timed(service,public,target):
    import torch
    gpu = service.store.mode!="lexical"
    if gpu:
        torch.cuda.synchronize()
    start = time.perf_counter_ns()
    row = service.answer(public)
    pred = parsed(row["text"],row["stopped"])
    solved = pred==target
    if gpu:
        torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns()-start)/1e6
    return dict(row,ms=elapsed,correct=solved,valid=pred is not None)


def stats(rows):
    def mean(group):
        return statistics.mean(x["ms"] for x in group) if group else None
    solved = sum(r["correct"] for r in rows)
    total = sum(r["ms"] for r in rows)
    hits = [r for r in rows if r.get("hit")]
    return dict(correct=solved,n=len(rows),valid=sum(r["valid"] for r in rows),
                ms=total,ms_per_correct=total/solved if solved else None,
                p95_ms=sorted(r["ms"] for r in rows)[math.ceil(.95*len(rows))-1],
                hits=len(hits),mean_hit_ms=mean(hits),mean_nonhit_ms=mean([r for r in rows if not r.get("hit")]),
                peak_kv_bytes=max(r.get("retained",0) for r in rows),
                prefill_tokens=sum(r.get("prefill_tokens",0) for r in rows))


def summarize(records):
    summary,mismatches = {},[]
    for label,trials in records.items():
        check(len(trials)==REPS,"missing repetition")
        reference = trials[0]["full"]["rows"]
        for repeat,trial in enumerate(trials):
            for mode in ARMS:
                rows = trial[mode]["rows"]
                check(len(rows)==len(reference)==24,"missing request")
                if mode=="lexical":
                    continue
                for n,(a,b) in enumerate(zip(reference,rows,strict=True)):
                    if (a["ids"],a["stopped"])!=(b["ids"],b["stopped"]):
                        mismatches.append(dict(trace=label,rep=repeat,arm=mode,index=n,full=a["ids"],actual=b["ids"]))
        summary[label]={}
        for mode in ARMS:
            by_rep = [stats(t[mode]["rows"]) for t in trials]
            summary[label][mode] = dict(by_rep=by_rep,median_ms=statistics.median(s["ms"] for s in by_rep))
    def paired(base,labels):
        return [sum(summary[k][base]["by_rep"][i]["ms"] for k in labels)/
                sum(summary[k]["second"]["by_rep"][i]["ms"] for k in labels) for i in range(REPS)]
    full,lru = [paired(k,["scan"]) for k in ("full","lru")]
    all_ratio = paired("full",summary)
    def hits(mode):
        return [sum(x[mode]["by_rep"][i]["correct"] for x in summary.values()) for i in range(REPS)]
    counts = {m:hits(m) for m in ARMS}
    complete = all(s["valid"]==24 for x in summary.values() for s in x["full"]["by_rep"])
    passes = (not mismatches and complete and min(counts["full"])>=58 and min(full+lru)>1
              and statistics.median(full)>=1.2 and statistics.median(lru)>=1.1 and statistics.median(all_ratio)>=1.05)
    regressions = [k for k in summary if statistics.median(paired("full",[k]))<1/1.1]
    dominated = min(counts["lexical"])>=max(counts["second"]) and max(paired("lexical",summary))<1.
    return dict(traces=summary,correct_per_72=counts,stream_differences=mismatches,
        full_all_valid=complete,scan_full_over_second=full,scan_lru_over_second=lru,
        aggregate_full_over_second=all_ratio,scan_policy_gate=passes,regressions=regressions,
        cpu_dominates=dominated,general_gate=passes and not regressions and not dominated)


def save(path,record):
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(wire(record)+b"\n")
    tmp.replace(path)


def verify(report):
    """Reconstruct all task labels, eligibility, admission decisions and summaries offline."""
    tasks = bank(report["seed"])
    check(report["complete"] and report["runner_sha256"]==sha(Path(__file__).read_bytes()) and
          report["fixture_sha256"]==sha(wire(tasks)) and report["gate"]==GATE and
          (report["model"],report["revision"],report["cap"],report["kv_byte_cap"],report["slot_cap"])
          ==(MODEL,REVISION,CAP,LIMIT,SLOTS),"identity drift")
    records = report["records"]
    check(set(records)==set(tasks),"missing trace")
    order = random.Random(report["seed"]+37)
    for rep in range(REPS):
        for label in order.sample(list(tasks),len(tasks)):
            trial = records[label][rep]
            check(trial["order"]==order.sample(ARMS,len(ARMS)),"counterbalance")
            for mode in ARMS:
                store = Store(mode)
                for row,(x,y) in zip(trial[mode]["rows"],tasks[label],strict=True):
                    answer = parsed(row["text"],row["stopped"])
                    check(row["correct"] is (answer==y) and row["valid"] is (answer is not None)
                          and 0<row["ms"]<math.inf,"incorrect scoring")
                    if mode=="lexical":
                        check(row["text"]==lexical(x) and row["stopped"],"lexical drift")
                        continue
                    ids = row["ids"]
                    check(1<=len(ids)<=CAP and row["stopped"]==(ids[-1] in report["stops"])
                          and all(i not in report["stops"] for i in ids[:-1]) and
                          (row["stopped"] or len(ids)==CAP),"invalid stop")
                    key = sha(wire(x["book"]))
                    hit = store.fetch(key) is not None
                    admit = False
                    if mode in ("lru","second") and not hit:
                        admit = store.insert(key,True,row["entry_bytes"])
                    check(row["hit"]==hit and row["admitted"]==admit and row["retained"]==store.bytes
                          and 0<row["cut"]<row["prompt_tokens"] and
                          row["prefill_tokens"]==row["prompt_tokens"]-(row["cut"] if hit else 0),"cache trace")
    check(report["summary"]==summarize(records),"summary drift")
    return report["summary"]


def run(args):
    import torch
    import transformers
    check(torch.cuda.is_available(),"requires CUDA")
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    tok = transformers.AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",device_map={"":0}).eval().requires_grad_(False)
    check(getattr(model.config,"_commit_hash",None) in (None,REVISION),"snapshot")
    torch.cuda.synchronize()
    setup = time.perf_counter()-start
    tasks = bank(args.seed)
    report = dict(id="MB180_r001",gate=GATE,complete=False,model=MODEL,revision=REVISION,seed=args.seed,
        runner_sha256=sha(Path(__file__).read_bytes()),fixture_sha256=sha(wire(tasks)),setup_s=setup,
        torch=str(torch.__version__),transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
        dtype=str(model.dtype),backend="sdpa",slot_cap=SLOTS,kv_byte_cap=LIMIT,cap=CAP,reps=REPS,
        scope="Synthetic single-request streams. CPU and CUDA timings are synchronized per request from "
              "public incident and structured book through validation. Includes prompt rendering and "
              "tokenization for all neural arms. KV cap on retained payload only. Peak CUDA allocation "
              "includes working memory and model. Shared setup, warmup and checkpoint I/O excluded.",
        records={k:[] for k in tasks})
    report["stops"] = sorted(Service(model,tok,"full").stop)
    save(args.out,report)
    order = random.Random(args.seed+37)
    with torch.inference_mode():
        warm = bank(args.seed+1)["shift"][:6]
        for mode in ARMS:
            service = Service(model,tok,mode)
            for public,target in warm:
                timed(service,public,target)
            del service
        for rep in range(REPS):
            for label in order.sample(list(tasks),len(tasks)):
                modes = order.sample(ARMS,len(ARMS))
                trial = dict(order=modes)
                for mode in modes:
                    service = Service(model,tok,mode)
                    torch.cuda.reset_peak_memory_stats()
                    rows = [timed(service,public,target) for public,target in tasks[label]]
                    trial[mode] = dict(rows=rows,peak_allocated=(torch.cuda.max_memory_allocated()
                                          if mode!="lexical" else None))
                    del service
                report["records"][label].append(trial)
                save(args.out,report)
                print(label,rep,{m:(stats(trial[m]["rows"])["correct"],round(stats(trial[m]["rows"])["ms"]))
                                    for m in modes},flush=True)
    report.update(summary=summarize(report["records"]),complete=True,elapsed_s=time.perf_counter()-start)
    verify(report)
    save(args.out,report)
    print({k:v for k,v in report["summary"].items() if k not in ("traces","stream_differences")},flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=SEED)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--out",type=Path)
    action.add_argument("--verify",type=Path)
    args = p.parse_args()
    if args.verify:
        result = verify(json.loads(args.verify.read_bytes()))
        print("verified",result["scan_policy_gate"],len(result["stream_differences"]))
    else:
        run(args)
