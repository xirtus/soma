"""Local-only checks. Never included in generation closure."""
from pathlib import Path
import sys,json,importlib.util
import worker as w
ROOT=Path(__file__).resolve().parent
ORIG=ROOT.parent/"mb058_r009"
CTRL=ROOT.parent/"mb058_r010"
ARCHIVE=ROOT.parent/"colab_20261214/034-mb058-r009"
ASSETS={"worker.py":"f913d9588ddc3c16d56e181f691fcbae0c3295f5e21b530d80b1b03d748244d0",
        "public.json":"08b5f1ac170d972443ba47203223d5c5cdb41670ddddd1119138817c2e60e35a"}
check=w.check
def digest(p):return w.sha(p.read_bytes())
def load(p):return json.loads(p.read_bytes())

check(digest(ORIG/"worker.py")=="5ba0aae6d2fb8a959b1be49b193100417a9e0dede31c611c2eea812d8f04c9de","discovery")
check(digest(CTRL/"worker.py")=="2b726f46407eeb3147a9aa009e50558035514dc0ebaef83905769eecf0ca0b2c","guard")
check(digest(ARCHIVE/"result.json")=="b5f3e651fd9d1ffbf6250b08656ee8022c5d2148d9acf3eae047990350b422e0","archive")
sys.path[:0]=[str(ORIG),str(ROOT.parent),str(ROOT.parents[2]/"a100-forge")]
import moonshot_lane as lane
import pinned_qwen14b as trusted
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
orig=module("old_worker",ORIG/"worker.py")
for k,h in orig.LOCAL.items():check(digest(ORIG/k)==h,"discovery pin "+k)
legacy=module("old_score",ORIG/"score.py")

def fixture():
    a,b=[(p/"worker.py").read_text() for p in (ORIG,CTRL)]
    expected=b[:b.index("SEED=")]+a[a.index("SEED="):a.index("def admit(")]+b[b.index("def admit("):]
    expected=expected.replace("MB058 r010.","MB058 r011.").replace('"gap","admit"','"gap","guard"')
    expected="\n".join(x for x in expected.split("\n") if not x.startswith("LOCAL="))
    check((ROOT/"worker.py").read_text()==expected and not hasattr(w,"LOCAL"),"worker changed")
    check((w.REV,w.MODEL,w.BLOBS)==(trusted.REV,trusted.MODEL,trusted.expected()),"weights")
    check({k:w.sha(v) for k,v in lane.closure(ROOT,list(ASSETS)).items()}==ASSETS,"only two assets")
    check(digest(ORIG/"public.json")==w.PUBLIC==ASSETS["public.json"],"original fixture")
    check(all(set(r)=={"source","queries"} for r in load(ROOT/"public.json")),"private fields")
    docs,labels,rows,cpu,times=legacy.fixture()
    old=load(ARCHIVE/"result.json")
    check(len(rows)==86 and len(docs)==16 and labels==old["labels"] and rows[25]["gold"]==6,"cohort")
    for d,rec in zip(docs,old["docs"],strict=True):check(all(rec[k]==v for k,v in d.items()),"tokens")
    check([(r,i,"guard" if a=="admit" else a) for r,i,a in orig.schedule()]==list(w.schedule()),"scheduling")
    return docs,labels,rows,cpu,times
if __name__=="__main__":print(len(fixture()[2]),ASSETS)
