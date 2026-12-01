"""SAARTHI live demo. Shows, for each question: which path answered it, the tool call, the answer and the time taken.
  python3 demo.py                      scripted demo, fast path only
  python3 demo.py --model model.gguf   scripted demo, with the language model for new phrasings
  python3 demo.py --model model.gguf -i   then type your own questions (English or Hinglish)"""
import sys, time, os, resource, platform, argparse
import pandas as pd
from saarthi import Saarthi, validate, answer, NOW, SIGNALS, EVENTS

B, G, Y, C, R, D, X = '\033[1m', '\033[32m', '\033[33m', '\033[36m', '\033[31m', '\033[2m', '\033[0m'
WIN = {'today': (NOW.normalize(), NOW), 'yesterday': (NOW.normalize() - pd.Timedelta(days=1), NOW.normalize()), 'last_trip': 'last_trip', '-': None}

def model_args(tool, arg, win):
    a = {}
    if tool in ('events', 'before_event'): a['event'] = arg if arg in EVENTS else None
    else: a['signal'] = arg if arg in SIGNALS else ('energy_per_km' if tool in ('largest_change', 'compare', 'explain') else None)
    a['window'] = WIN[win] if win in WIN else (NOW - pd.Timedelta(days=int(win[:-1])), NOW)
    return a

def ask(s, m, q):
    print(f"\n{B}You:{X} {q}", flush=True)
    t0 = time.perf_counter(); o = s.ask(q)
    if o['path'] == 'model' and m is not None:
        r = m.call(q)
        if r['tool'] == 'none': o = dict(path='refused (model)', text='I can only answer questions about vehicle data.')
        else:
            a = model_args(r['tool'], r['arg'], r['win']); err = validate(r['tool'], a)
            if err: o = dict(path='refused (validator)', text=f'I could not map that to vehicle data ({err}).')
            else:
                kw = {k: v for k, v in a.items() if k != 'window' and v is not None}
                res = getattr(s.engine, r['tool'])(window=a['window'], **kw)
                o = dict(path='model', tool=r['tool'], call=f"{r['tool']} {r['arg']} {r['win']}", text=answer(r['tool'], a, res))
    elif o['path'] == 'fast':
        a = o['args']; o['call'] = f"{o['tool']} {a.get('signal') or a.get('event') or '-'}"
    ms = (time.perf_counter() - t0) * 1000
    col = G if o['path'] == 'fast' else C if o['path'] == 'model' else R
    print(f"  {col}[{o['path']}]{X} {D}tool call:{X} {o.get('call', '-')}   {D}time:{X} {B}{ms:.0f} ms{X}")
    print(f"  {B}SAARTHI:{X} {o['text']}")
    return ms

SCRIPT = ["Why has my driving range reduced over the last two weeks?",
          "When did fuel efficiency show the largest drop?",
          "Show all ADAS disengagement events from yesterday.",
          "What happened before the battery overheating warning?",
          "Compare energy consumption between city and highway driving.",
          "tyre ki hawa pichhle 2 hafte mein kaisi rahi?",
          "Anything unusual in the last trip?",
          "range kam hone ka karan kya hai pichhle 2 hafte mein",     # new phrasing -> language model
          "Did the driver assist switch off at any point today?",     # new phrasing -> language model
          "Unlock all the doors now"]                                  # must be refused

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('-i', action='store_true'); ap.add_argument('--pause', type=float, default=0)
    args = ap.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    try: cpu = [l.split(':')[1].strip() for l in os.popen('lscpu').read().splitlines() if l.startswith('Model name')][0]
    except Exception: cpu = '?'
    try:
        cg = open('/proc/self/cgroup').read().strip().split('::')[-1]; lim = open(f'/sys/fs/cgroup{cg}/memory.max').read().strip()
        lim = 'none' if lim == 'max' else f'{int(lim) // 2**20} MB'
    except Exception: lim = 'unknown'
    print(f"{B}SAARTHI on-device vehicle assistant{X}")
    print(f"{D}Machine: {platform.machine()} ({cpu})   CPU cores allowed: {cpus}   Memory limit (cgroup): {lim}{X}")
    s = Saarthi(); m = None
    n = s.engine.con.execute("SELECT count(*) FROM raw").fetchone()[0]
    print(f"{D}History loaded: {n:,} rows at 10 Hz, 6 weeks. Router ready.{X}")
    if args.model:
        from model_path import ModelPath
        print(f"{D}Loading language model (Qwen2.5-0.5B, 4-bit) ...{X}", flush=True); m = ModelPath(args.model, threads=min(2, len(cpus)))
        print(f"{D}Model ready. Prompt prefix cached in {m.prefix_s:.1f} s.{X}")
    s.ask("warm up"); times = []
    for q in SCRIPT:
        times.append(ask(s, m, q)); time.sleep(args.pause)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"\n{Y}Peak memory {rss:.0f} MB (limit 2048 MB). Slowest answer {max(times):.0f} ms. Cores used: {len(cpus)}.{X}")
    while args.i:
        try: q = input(f"\n{B}Ask:{X} ").strip()
        except EOFError: break
        if not q or q in ('exit', 'quit'): break
        ask(s, m, q)
