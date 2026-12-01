"""Record a command's terminal output with real timing as an asciicast v2 file.
Usage: python3 tools/record.py out.cast cmd args..."""
import sys, os, pty, time, json, select, subprocess
out, cmd = sys.argv[1], sys.argv[2:]
master, slave = pty.openpty()
p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=slave, stderr=slave, close_fds=True); os.close(slave)
t0 = time.time()
with open(out, 'w') as f:
    f.write(json.dumps({"version": 2, "width": 110, "height": 30, "timestamp": int(t0), "command": ' '.join(cmd)}) + '\n')
    while True:
        r, _, _ = select.select([master], [], [], 0.2)
        if r:
            try: data = os.read(master, 65536)
            except OSError: break
            if not data: break
            text = data.decode('utf-8', 'replace'); sys.stdout.write(text); sys.stdout.flush()
            f.write(json.dumps([round(time.time() - t0, 3), "o", text]) + '\n')
        elif p.poll() is not None: break
sys.exit(p.wait())
