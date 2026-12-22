"""MB120_r004 frozen strong-prompt stock versus r003 format-only intervention.
The executable oracle and compiler stay on the local Mac.
"""
import argparse
import base64
import json
from pathlib import Path
import random
import tempfile
import experiment_mb120_r003_cpp_transfer as prior

SEED=120003 # retain the selected intervention, only prompts and tests change
ORDER_SEED=120004
ARMS=("stock","format")
BATCH=8
GATE=dict(primary="Execution after one Markdown fence, comments and redundant supplied headers. "
          "At least 12 net additional passes of 112 and one-sided exact algorithm-group sign p<=.05. "
          "No strict execution loss. Secondary raw and fence-only scores are descriptive.",
          max_bytes=131072,max_abs_drift_pct=.45,max_fit_s=60,max_gen_ratio=1.20,
          max_amortized_ratio=1.25,
          cost="Synchronized generation wall, including failed batches. Amortized over 112 prompts, including "
               "one basis, fit, serialization, reload and merge. Excludes both models' common Q4 startup and local verification.",
          scope="One fixed format adapter recipe including three trivial C++ anchors. Two formulations per algorithm "
                "are repeated observations. Family sign test assumes independent symmetric nonzero group signs. "
                "This is a bounded C++ subset and one fixed seed, not unrestricted code correctness.")
# Two descriptions per algorithm. Labels are opaque and randomized independently of the task order.
SCALAR=[
("Are the three inputs positive side lengths of a nondegenerate triangle? Return 1 for yes, 0 for no.",
 "Return 1 if a triangle of positive area can have sides x,y,z; return 0 otherwise."),
("Compute the greatest common divisor of all three magnitudes. Return zero for three zeros.",
 "Return gcd(abs(x),abs(y),abs(z)), using zero for gcd(0,0,0)."),
("Count positions whose value equals the sum of the other two values.",
 "For each input, check if it equals the remaining pair added together. Return how many checks succeed."),
("Count how many of x,y,z are odd, including negative odd numbers.",
 "Return the number of inputs not divisible by two."),
("Return 1 when x,y,z in that order form an arithmetic progression, otherwise 0.",
 "Do both steps from x to y to z have equal signed size? Return 1 or 0."),
("Let a ball start at x with velocity y. Each tick, move by the velocity then increase velocity by one. Return position after abs(z) ticks.",
 "Simulate abs(z) turns starting at x. The successive increments begin at y and increase by one each turn. Return the endpoint."),
("Return the number of positive integer divisors of abs(x+y+z), using zero when the sum is zero.",
 "Count positive factors of the magnitude of the sum of all inputs. By convention zero has count zero."),
("Find how many positive perfect squares lie in the closed interval with endpoints x and y, in either order. Ignore z.",
 "Count squares of positive integers from min(x,y) through max(x,y), inclusive. The last parameter is unused."),
("Return the fewest moves from x to y if each move changes position by at most abs(z) integer units. Return -1 if impossible.",
 "Starting at x reach y in a minimum number of steps of any integer size up to abs(z), in either direction. Return the count or -1 if impossible."),
("Compute the floor of the arithmetic mean of the three signed inputs.",
 "Average the three numbers, rounding toward negative infinity to get an integer."),
("Let a=x, b=y. Repeat abs(z) times: replace (a,b) simultaneously by (b,a+b). Return a.",
 "Return term abs(z) of a sequence beginning at index zero with x,y, where each later term adds its two predecessors."),
("Count integers i from 1 to abs(z) for which x*i+y is positive.",
 "How many i in [1,abs(z)] satisfy x times i plus y strictly greater than zero?"),
("Return the sum of cubes of x,y,z.",
 "Cube each of the three numbers separately and add the results."),
("Count the set bits of the nonnegative integer abs(x)+abs(y)+abs(z).",
 "Add the three magnitudes, then count ones in the binary representation of that total."),
("Return 1 if the decimal representation of abs(100*x+10*y+z) is a palindrome, else 0. Zero is a palindrome.",
 "Form the magnitude of 100*x+10*y+z. Does it read identically backwards in decimal without leading zeros? Include zero. Return 1 or 0."),
("Return the least common multiple of abs(x) and abs(y), or zero if either is zero, then add z.",
 "Add z to the nonnegative lcm of x and y, taking lcm with zero to be zero."),
("Find the nearest integer to x among y and z. Break ties by choosing the smaller value. Return the chosen value.",
 "Choose y or z to minimize its distance from x. On a tie return the lesser candidate."),
("Find the number of fixed points in the list x,y,z, meaning positions at which the value equals its zero-based index.",
 "Count true statements among x equals zero, y equals one, z equals two."),
("Return 1 if the sum of x,y,z is a positive prime and 0 otherwise.",
 "Test whether x+y+z is prime. Sums below two return 0. Return 1 for a prime, otherwise 0."),
("Return the squared distance from (x,y) to (z,z).",
 "Compute the square of the Euclidean distance between points (z,z) and (x,y)."),
("Return the number of integral solutions (a,b) with 0<=a<=abs(x), 0<=b<=abs(y) and a+b=z.",
 "Count ordered nonnegative pairs summing to z whose first and second values do not exceed abs(x) and abs(y) respectively."),
("Interpret x,y,z as votes. Return the repeated value when some value occurs at least twice; if all differ return -99.",
 "Return the majority element of the three numbers, or -99 when none exists."),
("Starting with abs(x), repeatedly divide by two using integer division until the value is at most abs(y). Return the number of divisions plus z.",
 "How many halvings with floor rounding take abs(x) down to at most abs(y)? Add z to this count."),
("Evaluate x*t*t + y*t + z at every integer t between -4 and 4 inclusive. Return the smallest value.",
 "Find the minimum of the quadratic x*t^2+y*t+z on the nine integer arguments from -4 through 4."),
("Count how many times the decimal digit abs(z)%10 occurs in abs(x*y). Zero is written as one digit.",
 "Write the magnitude of x times y in decimal, including zero as 0. Count digits equal to the last digit of abs(z)."),
("Return the sum of positive integers at most abs(z) that divide both x and y. Any positive integer divides zero.",
 "Add all common positive divisors of x,y bounded above by abs(z). Include every such candidate when both x and y are zero."),
("In how many distinct orders can the three values x,y,z be arranged? Equal entries are indistinguishable.",
 "Count unique permutations of the three input values, allowing duplicates in the inputs."),
("Return the smallest nonnegative integer n such that n*n is at least abs(x*y+z).",
 "Compute the ceiling of the square root of the magnitude of x*y+z.")]
VECTOR=[
("Count distinct values appearing in v. Ignore k.",
 "Return how many different integers occur in the vector, regardless of k."),
("Return the number of pairs i<j whose values add up to k.",
 "Count unordered pairs of different positions summing to k, retaining multiplicity."),
("How many nonempty contiguous subarrays have sum exactly k?",
 "Count intervals of one or more consecutive entries with total k."),
("Return the first zero-based index with equal sums on the two sides, excluding that index itself, or -1. Ignore k.",
 "Find the leftmost balance point where the entries strictly before it and strictly after it have equal totals. Return its zero-based position or -1. Ignore k."),
("Remove every occurrence of k conceptually. Return 1 if the remaining vector is a palindrome and 0 otherwise. Empty counts as a palindrome.",
 "Skip entries equal to k. Is what remains identical in reverse order? Return 1 for yes including empty, 0 for no."),
("Return the maximum sum of a contiguous slice of v, allowing an empty slice worth zero. Ignore k.",
 "Choose consecutive entries with greatest total, or none if preferable. Return that total. The parameter k is unused."),
("Return the second largest distinct value of v, or k if fewer than two distinct values exist.",
 "Discard all copies of the maximum and return the largest remaining entry, falling back to k if impossible."),
("Count the entries that occur exactly once in v. Ignore k.",
 "How many values have frequency one in this vector? Do not use k."),
("Each entry changes a balance starting at k. Return the first zero-based index after whose change the balance is negative, or -1.",
 "Start at k and add successive entries. At which zero-based position is the updated sum first below zero? Return -1 if never."),
("Return the number of adjacent changes of sign after ignoring zeros. Ignore k.",
 "Drop zero entries then count neighbors of opposite sign. The last parameter is unused."),
("Compute the squared Euclidean norm of the vector after replacing each entry x by x-k.",
 "Subtract k from each value, square each difference, then return their sum."),
("Return the number of entries strictly greater than every earlier entry. Count the first entry if present. Ignore k.",
 "Count new strict record highs while scanning left to right, including the initial element. Ignore k."),
("Return 1 if any two distinct positions contain equal values at most abs(k) indices apart, else 0.",
 "Are there two equal values whose positive index distance is bounded by abs(k)? Answer 1 or 0."),
("Return the number of nonempty prefixes with total divisible by abs(k). For k=0 count prefixes summing to zero.",
 "Track the running sum after each entry. Count multiples of k among these totals, using only zero if k is zero."),
("Find the greatest possible later entry minus earlier entry, or zero if no profitable increase exists. Ignore k.",
 "Buy at one position and sell strictly later for maximum profit, or abstain. Return the best profit. Ignore k."),
("Return the zero-based position of the first element of v whose total frequency is exactly two. Return -1 if absent. Ignore k.",
 "Which index first holds a value appearing exactly twice in the vector? Return a zero-based index or -1. Ignore k."),
("Return 1 when v can become nondecreasing by deleting at most one element. Otherwise return 0. Ignore k.",
 "Is the sequence already sorted in ascending order with ties allowed, or can removing one entry achieve that? Return 1 or 0. Ignore k."),
("Return the minimum number of unit increments needed to make v nondecreasing without rearranging it. Ignore k.",
 "Only increases by one are permitted. Find their minimum count to ensure every entry is at least its predecessor. Ignore k."),
("Sum the maximum values of all consecutive windows of width k. Return 0 if k is not a positive valid width.",
 "For every slice of exactly k successive entries take its maximum and add these maxima. Return zero when k<=0 or k exceeds the length."),
("Count triples of positions i<j<l whose entries are strictly increasing. Ignore k.",
 "How many strictly increasing subsequences of length three exist, counting position choices? Ignore k."),
("Return the smallest positive integer absent from v, ignoring k.",
 "Find the first missing number in the sequence 1,2,3,... when membership is tested against v. Do not use k."),
("Return the number of distinct values present both before and after a split at position k. The left part contains k entries. Invalid splits give 0.",
 "For 0<=k<=size, count different numbers shared by the first k entries and the remainder. Otherwise return zero."),
("Sum entries whose zero-based index and value are either both even or both odd. Ignore k.",
 "Return the total of vector elements having the same parity as their zero-based position. Ignore k."),
("Count entries that are strictly larger than both immediate neighbors. Endpoints never qualify. Ignore k.",
 "How many strict local peaks have an entry on each side smaller than themselves? Do not use k."),
("Return the length of the longest consecutive block of identical values, or zero if empty. Ignore k.",
 "Count how many elements belong to the longest constant run. An empty vector gives zero. Ignore k."),
("Find the least number of initial entries whose sum reaches or exceeds k, allowing zero entries. Return -1 if impossible.",
 "Return the shortest prefix length with total at least k. Include the empty prefix. Use -1 if no prefix qualifies."),
("Find the maximum product of any two different positions, returning k for fewer than two entries.",
 "Choose two entries with distinct indices and maximize their product. Return this product or k if no pair exists."),
("Return the total number of swaps of adjacent inverted pairs required to sort v into nondecreasing order. Ignore k.",
 "Count strict inversions, meaning pairs i<j with v[i]>v[j]. Ignore k.")]


def tasks():
    rng=random.Random(ORDER_SEED)
    names=rng.sample(range(10000,99999),112)
    rows=[]
    for group,pair in enumerate(SCALAR+VECTOR):
        args="long long x, long long y, long long z" if group<28 else "const std::vector<int>& v, long long k"
        bounds="All inputs are integers in [-12,12]." if group<28 else "Length is 0 to 14. Entries and k are integers in [-9,9]."
        for variant,description in enumerate(pair):
            name=f"probe_{names.pop()}"
            sig=f"long long {name}({args})"
            rows.append(dict(group=group,variant=variant,id=name,signature=sig,
                             user=f"Implement C++ `{sig}`. {description} {bounds}"))
    rng.shuffle(rows)
    return rows


def contract():
    return dict(schema="soma.MB120.format.v4",model=prior.MODEL,revision=prior.REVISION,seed=SEED,
                arms=list(ARMS),batch=BATCH,system=prior.STRONG,cap=prior.CAP,tasks=tasks(),gate=GATE,
                training=prior.training("format"),order_seed=ORDER_SEED,
                files={Path(f).name:prior.digest(Path(f).read_bytes()) for f in (__file__,prior.__file__)})


def run(seed,out):
    import torch
    import transformers
    prior.torch=torch  # r003 imports torch only under its CLI guard.
    if seed!=SEED:
        raise ValueError("fixed training seed")
    torch.manual_seed(seed)
    start=prior.stamp()
    opts=dict(revision=prior.REVISION,local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(prior.MODEL,padding_side="left",**opts)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    host=transformers.AutoModelForCausalLM.from_pretrained(prior.MODEL,dtype=torch.bfloat16,
        device_map={"":0},**opts).eval().requires_grad_(False)
    n=prior.quantize_spine_asym_4bit_inplace(host,64)
    prior.install_masks(host)
    mods=prior.modules(host,prior.LAYERS)
    base={k:m.weight.detach().clone() for k,m in mods.items()}
    info=dict(contract=contract(),setup_s=prior.stamp()-start,torch=str(torch.__version__),
              transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),quantized_tensors=n,
              rows=[],batches=[],drift={},complete=False)
    def save():
        tmp=out.with_suffix(".tmp")
        tmp.write_text(json.dumps(info,allow_nan=False))
        tmp.replace(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    save()
    now=prior.stamp()
    q=prior.basis(host,tok,mods)
    info["basis_s"]=prior.stamp()-now
    params,loss=prior.distill(host,tok,mods,q,"format",seed)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"format.soma_cart"
        size,crc=prior.pack_soma_cart(params,str(path))
        cart,actual,check=prior.load_soma_cart(str(path),host.device)
        raw=path.read_bytes()
        if size!=actual or size!=len(raw) or crc!=check or set(cart)!=set(mods):
            raise ValueError("packed adapter")
    for k,m in mods.items():
        a,b=cart[k]
        m.weight.copy_(prior.quantize_asym_q4_g64(base[k].float()+a@b,64).to(m.weight.dtype))
    info.update(fit_s=prior.stamp()-now,loss=loss,bytes=size,crc32=crc,sha256=prior.digest(raw),
                cart_b64=base64.b64encode(raw).decode())
    weights=dict(stock=base,format={k:m.weight.detach().clone() for k,m in mods.items()})
    def swap(arm):
        for k,m in mods.items():
            m.weight.copy_(weights[arm][k])
    eos=host.generation_config.eos_token_id
    stops=eos if isinstance(eos,list) else [eos]
    info["stops"]=stops
    with torch.no_grad():
        for arm in ARMS:
            swap(arm)
            info["drift"][arm]=prior.ppl(host,tok)
            warm=tok(["Write a short function."]*BATCH,return_tensors="pt").input_ids.to(host.device)
            host.generate(warm,do_sample=False,max_new_tokens=6,pad_token_id=tok.pad_token_id)
        rows=tasks()
        for offset in range(0,len(rows),BATCH):
            group=rows[offset:offset+BATCH]
            prompts=[prior.chat(tok,prior.STRONG,r["user"]) for r in group]
            inp=tok(prompts,add_special_tokens=False,padding=True,return_tensors="pt").to(host.device)
            for arm in ARMS if offset//BATCH%2==0 else ARMS[::-1]:
                swap(arm)
                then=prior.stamp()
                output=host.generate(**inp,max_new_tokens=prior.CAP,do_sample=False,use_cache=True,
                                     pad_token_id=tok.pad_token_id)
                elapsed=prior.stamp()-then
                ids=output[:,inp.input_ids.shape[1]:].tolist()
                info["batches"].append(dict(arm=arm,offset=offset,seconds=elapsed,steps=len(ids[0])))
                for task,prompt,x,y in zip(group,prompts,inp.input_ids.tolist(),ids,strict=True):
                    end=next((j+1 for j,t in enumerate(y) if t in stops),len(y))
                    text=tok.decode(y[:end],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    info["rows"].append(dict(id=task["id"],arm=arm,prompt=prompt,input_ids=x,tokens=y[:end],
                                         text=text,sha256=prior.digest(text.encode()),truncated=y[end-1] not in stops))
            print(offset,len(info["rows"]),round(prior.stamp()-start,2),flush=True)
            save()
    info.update(complete=True,elapsed_s=prior.stamp()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    save()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.seed,args.out)
