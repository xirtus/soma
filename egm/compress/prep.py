# SPDX-License-Identifier: GPL-3.0-or-later
"""Cache teacher log-probs, calibration activations and the float baseline."""
import time, torch
from common import *
t=time.time(); m=load_model(); print("load",time.time()-t)
t=time.time(); lp=teacher_logprobs(m); print("teacher",time.time()-t, lp.shape)
t=time.time(); r=evaluate(m,lp); print("eval",time.time()-t); log_result("float",{**r,"bpw_mlp":16})
t=time.time(); a=calib_acts(m); print("acts",time.time()-t,a.shape)
