import unittest
import math
import mb060_r009_power as p


class Planning(unittest.TestCase):
    def test_paired_ratio_influence(self):
        data=p.pilot()
        labels,cov,loo=p.contrasts(data)
        self.assertEqual(cov.shape,(18,18))
        for fit in "AB":
            idx=list(labels).index(fit+"/all")
            # Independent stratified delete-one jackknife check.
            f,g=[data["arms"][fit+"_high_"+k]["losses"] for k in ("feedback","gain")]
            den=sum(row["tokens"] for row in f.values())
            nums={k:row["tokens"]*(row["nll"]-g[k]["nll"]) for k,row in f.items()}
            pseudo=[]
            for domain in p.DOMAINS:
                keys=[k for k in f if k.startswith(domain+"/")]
                keep_num=sum(nums[k] for k in keys)
                keep_den=sum(f[k]["tokens"] for k in keys)
                for k in keys:
                    num=sum(nums.values())-keep_num+(keep_num-nums[k])*16/15
                    count=den-keep_den+(keep_den-f[k]["tokens"])*16/15
                    pseudo.append(num/count)
            self.assertAlmostEqual(min(pseudo),loo[fit]["min"])
            self.assertAlmostEqual(max(pseudo),loo[fit]["max"])
            se=math.sqrt(sum(15/16*sum((x-sum(group)/16)**2 for x in group)
                       for group in [pseudo[i:i+16] for i in range(0,64,16)]))
            self.assertAlmostEqual(se,math.sqrt(cov[idx,idx]/16),delta=.00005)

    def test_design(self):
        result=p.analyze(p.pilot())
        n=result["guards"]["B/all"]["single_guard_n_per_domain"]
        self.assertTrue(5900<n<6100)
        sim=result["simultaneous"]
        self.assertGreater(sim["required_per_domain"]["0.8"],n)
        self.assertEqual(sim["most_binding"],"B/all")
        values=list(sim["power_by_n_per_domain"].values())
        self.assertEqual(values,sorted(values))
