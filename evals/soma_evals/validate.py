# SPDX-License-Identifier: Apache-2.0
"""Suite self-check: every task must fail as shipped and pass with its reference solution."""
import concurrent.futures as cf

from . import verify


def check_task(task):
    """Returns (ok, message, tests_ok_with_solution)."""
    sol = verify.solution_files(task)
    if set(sol) - set(task.editable) or not sol:
        return False, "solution/ must hold at least one editable file and nothing else", []
    before = verify.verify(task, None)
    if before["pass"]:
        return False, "starting workspace already passes the verifier", []
    after = verify.verify(task, sol)
    if not after["pass"]:
        return False, f"reference solution fails ({after['failure']}):\n{after['log'][-1500:]}", []
    if task.verify["type"] == "cargo_test" and not task.verify.get("expect_tests"):
        return False, "verify.expect_tests is empty (fill it from the solution's passing tests)", after["tests_ok"]
    return True, f"fails before ({before['failure']}), passes after, {len(after['tests_ok'])} tests", after["tests_ok"]


def check_suite(tasks, jobs=4):
    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        return list(zip(tasks, ex.map(check_task, tasks)))
