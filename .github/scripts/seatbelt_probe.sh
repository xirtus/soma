#!/bin/sh
# Temporary: which sandbox-exec profile lets a server and client talk on loopback
# while blocking everything else. Prints one line per profile.
sw_vers || true
cat > /tmp/probe.py <<'PY'
import socket, sys, threading
s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen()
threading.Thread(target=lambda: s.accept(), daemon=True).start()
out = []
try:
    socket.create_connection(s.getsockname(), timeout=3).close(); out.append("loopback=ok")
except OSError as e: out.append("loopback=" + str(e))
try:
    socket.create_connection(("1.1.1.1", 443), timeout=3).close(); out.append("internet=REACHED")
except OSError as e: out.append("internet=blocked(" + str(e) + ")")
print(" ".join(out))
PY
try() { printf '%s: ' "$1"; sandbox-exec -p "$2" python3 /tmp/probe.py 2>&1 | tail -1; }
try none '(version 1)(allow default)'
try A '(version 1)(allow default)(deny network*)(allow network* (local ip "localhost:*"))(allow network* (remote ip "localhost:*"))(allow network* (remote unix-socket))'
try B '(version 1)(allow default)(deny network-outbound)(allow network-outbound (remote ip "localhost:*"))(allow network-outbound (remote unix-socket))'
try C '(version 1)(allow default)(deny network*)(allow network-bind (local ip "*:*"))(allow network-inbound (local ip "localhost:*"))(allow network-outbound (remote ip "localhost:*"))(allow network-outbound (remote unix-socket))'
try D '(version 1)(allow default)(deny network-outbound (remote ip "*:*"))(allow network-outbound (remote ip "localhost:*"))'
try E '(version 1)(allow default)(deny network*)(allow network* (remote ip "localhost:*"))(allow network* (local ip "*:*"))'
