# SPDX-License-Identifier: GPL-3.0-or-later
"""A checkable toy reward: the task asks for one lowercase word. Reads rollouts, writes rewards.

    1.0   exactly one lowercase word (a trailing full stop is allowed)
    0.6   one word, wrong case
    else  0.5 for two words, falling to 0 at twelve words or more
"""
import json
import sys

rollouts, rewards = sys.argv[1], sys.argv[2]
with open(rewards, "w") as out:
    for line in open(rollouts):
        r = json.loads(line)
        words = r["completion"].strip().rstrip(".").split()
        if len(words) == 1:
            reward = 1.0 if words[0].isalpha() and words[0].islower() else 0.6
        elif not words:
            reward = 0.0
        else:
            reward = max(0.0, 0.5 * (12 - len(words)) / 10)
        out.write(json.dumps({"id": r["id"], "reward": reward}) + "\n")
