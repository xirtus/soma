#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run a command that can write only below one directory (Linux, Landlock, no privileges needed).

    confine_linux.py RW_DIR -- cmd args...     confine, then exec cmd
    confine_linux.py --probe                   exit 0 if this kernel can confine fully (Landlock ABI >= 3)

Reads and execution stay unrestricted: the toolchain needs them. Every way of changing the
filesystem (write, truncate, create, remove, rename or link across directories) is denied outside
RW_DIR, except writing to /dev/null, /dev/zero and /dev/tty. The rules are inherited by every child
and cannot be lifted. Network isolation is the caller's job (`unshare -rn`).
"""
import ctypes
import os
import sys

_SYS_CREATE_RULESET, _SYS_ADD_RULE, _SYS_RESTRICT_SELF = 444, 445, 446  # same on every architecture
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38

WRITE_FILE, REMOVE_DIR, REMOVE_FILE = 1 << 1, 1 << 4, 1 << 5
MAKE_ALL = sum(1 << b for b in range(6, 13))  # char, dir, reg, sock, fifo, block, sym
REFER, TRUNCATE = 1 << 13, 1 << 14            # ABI 2, ABI 3
_DEVICES = ("/dev/null", "/dev/zero", "/dev/tty")


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long


def _syscall(*args):
    r = _libc.syscall(*args)
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return r


def abi():
    """Landlock ABI version, 0 if the kernel has none or it is switched off."""
    try:
        return int(_syscall(ctypes.c_long(_SYS_CREATE_RULESET), None, ctypes.c_size_t(0),
                            ctypes.c_uint32(_CREATE_RULESET_VERSION)))
    except OSError:
        return 0


def confine(rw_dir):
    """Restrict this process and its future children to writing below rw_dir."""
    version = abi()
    if version < 1:
        raise OSError("Landlock is not available on this kernel")
    if version < 3:
        raise OSError(f"Landlock ABI {version} lacks TRUNCATE confinement (need ABI >= 3)")
    handled = WRITE_FILE | REMOVE_DIR | REMOVE_FILE | MAKE_ALL | REFER | TRUNCATE
    attr = _RulesetAttr(handled)
    ruleset = _syscall(ctypes.c_long(_SYS_CREATE_RULESET), ctypes.byref(attr),
                       ctypes.c_size_t(ctypes.sizeof(attr)), ctypes.c_uint32(0))

    def allow(path, access):
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = _PathBeneathAttr(access & handled, fd)
            _syscall(ctypes.c_long(_SYS_ADD_RULE), ctypes.c_int(ruleset), ctypes.c_int(_RULE_PATH_BENEATH),
                     ctypes.byref(rule), ctypes.c_uint32(0))
        finally:
            os.close(fd)

    allow(rw_dir, handled)
    for dev in _DEVICES:
        if os.path.exists(dev):
            allow(dev, WRITE_FILE | TRUNCATE)
    if _libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS)")
    _syscall(ctypes.c_long(_SYS_RESTRICT_SELF), ctypes.c_int(ruleset), ctypes.c_uint32(0))
    os.close(ruleset)


def main(argv):
    if argv == ["--probe"]:
        return 0 if abi() >= 3 else 1
    if len(argv) < 3 or argv[1] != "--":
        print(__doc__, file=sys.stderr)
        return 2
    try:
        confine(argv[0])
    except OSError as e:
        # Never run the command unconfined: the caller asked for a sandbox.
        print(f"confine_linux: cannot confine writes to {argv[0]}: {e}", file=sys.stderr)
        return 125
    try:
        os.execvp(argv[2], argv[2:])
    except OSError as e:
        print(f"confine_linux: {argv[2]}: {e}", file=sys.stderr)
        return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
