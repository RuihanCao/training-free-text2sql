# Apply the repo's fix_sql_values_fuzzy (verbatim logic) to GOLD SQL; measure result changes.
import json, sqlite3, os, sys, io, contextlib, time
import sqlglot
from sqlglot import exp
from rapidfuzz import process, fuzz
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402

ROOT = os.path.dirname(data.DEV_JSON)
dev = json.load(open(f"{ROOT}/dev.json"))
DBR = f"{ROOT}/dev_databases/dev_databases"

def fuzzy(db_path, sql_query, node_types, threshold=85):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True); cur = conn.cursor()
    try: parsed = sqlglot.parse_one(sql_query, read="sqlite")
    except Exception: return sql_query, [], "parsefail"
    tables = [t.name for t in parsed.find_all(exp.Table)]
    fixes, skipped = [], 0
    for node in parsed.find_all(*node_types):
        l, r = node.left, node.right
        col = val = None
        if isinstance(l, exp.Column) and isinstance(r, exp.Literal) and r.is_string: col, val = l, r
        elif isinstance(r, exp.Column) and isinstance(l, exp.Literal) and l.is_string: col, val = r, l
        if not (col and val): continue
        cands = []
        for t in tables:
            try:
                cur.execute(f"PRAGMA table_info({t})")
                if col.name in [c[1] for c in cur.fetchall()]:
                    cur.execute(f"SELECT DISTINCT {col.name} FROM {t} WHERE {col.name} IS NOT NULL LIMIT 2000")
                    cands += [str(x[0]) for x in cur.fetchall()]
            except Exception: skipped += 1; continue
        if not cands: continue
        m = process.extractOne(val.this, cands, scorer=fuzz.ratio, score_cutoff=threshold)
        if m and m[0] != val.this:
            fixes.append((val.this, m[0])); val.set("this", m[0])
    conn.close()
    return parsed.sql(dialect="sqlite"), fixes, skipped

def run(db, sql):
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True); t0 = time.time()
    conn.set_progress_handler(lambda: 1 if time.time()-t0 > 20 else 0, 10000)
    try: return set(conn.execute(sql).fetchall())
    except Exception as e: return f"ERR {e}"
    finally: conn.close()

variants = {"EQ (main/ablation)": (exp.EQ,), "EQ+LIKE (heldout)": (exp.EQ, exp.Like, exp.ILike)}
stats = {k: dict(rewritten=0, value_fixed=0, result_changed=0, broke_examples=[]) for k in variants}
textonly_changed = 0
for i, it in enumerate(dev):
    db = f"{DBR}/{it['db_id']}/{it['db_id']}.sqlite"
    gold = run(db, it["SQL"])
    if isinstance(gold, str): continue
    for k, nt in variants.items():
        with contextlib.redirect_stdout(io.StringIO()):
            new, fixes, _ = fuzzy(db, it["SQL"], nt)
        s = stats[k]
        if new.strip() != it["SQL"].strip(): s["rewritten"] += 1
        if fixes: s["value_fixed"] += 1
        res = run(db, new)
        if res != gold:
            s["result_changed"] += 1
            if not fixes and k.startswith("EQ ("): textonly_changed += 1
            if len(s["broke_examples"]) < 6: s["broke_examples"].append((it["question_id"], fixes, str(res)[:80], str(gold)[:80]))
    if i % 300 == 0: print("progress", i, flush=True)
print(json.dumps(stats, indent=1, ensure_ascii=False))
print("result changed with NO value fix (sqlglot round-trip only):", textonly_changed)
