"""Eval-set loading: corrected subsets (c142/c100/c42), held-out BIRD dev, Arcwise (aw498)."""
import json
import os

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("TFSQL_DATA", os.path.join(_REPO, "data"))  # see data/README.md
CORR = os.environ.get("TFSQL_CORR", f"{DATA}/dev_corrected")
DEV_JSON = f"{DATA}/dev/dev_20240627/dev.json"
DEV_DB_ROOT = f"{DATA}/dev/dev_20240627/dev_databases/dev_databases"
CORR_DB_ROOT = os.environ.get("CORR_DB_ROOT", f"{CORR}/dev_databases")
ARCWISE_JSON = os.environ.get("TFSQL_ARCWISE", f"{DATA}/arcwise/arcwise_plat_sql_only_with_diff.json")
WORK = os.environ.get("TFSQL_WORK", os.path.join(_REPO, "work"))  # run outputs


def db_path(root, db_id):
    return os.path.join(root, db_id, f"{db_id}.sqlite")


def schema_cache():
    return json.load(open(f"{CORR}/bird_schema_cache.json"))


def load_eval_set(name):
    """Returns list of dict rows with keys: key, db_id, question, evidence, SQL, difficulty,
    question_id, db, gold_key; plus gold source info."""
    corr = json.load(open(f"{CORR}/dev_dataset_indexed.json"))
    if name in ("c142", "c100", "c42"):
        rows = []
        for i, s in enumerate(corr):
            if name == "c100" and i < 42:
                continue
            if name == "c42" and i >= 42:
                continue
            r = dict(s)
            r["key"] = f"c{i}"
            r["global_index"] = i
            r["db"] = db_path(CORR_DB_ROOT, s["db_id"])
            rows.append(r)
        return rows
    if name == "heldout":
        excl = {int(s["question_id"]) for s in corr}
        assert len(excl) == 140, len(excl)
        dev = json.load(open(DEV_JSON))
        rows = []
        for s in dev:
            if int(s["question_id"]) in excl:
                continue
            r = dict(s)
            r["key"] = f"h{s['question_id']}"
            r["db"] = db_path(DEV_DB_ROOT, s["db_id"])
            rows.append(r)
        assert len(rows) == 1394, len(rows)
        return rows
    if name == "aw498":
        # Arcwise-Plat-SQL (Jin et al. 2026): BIRD Mini-Dev, expert-corrected gold SQL.
        # Question/evidence as released. Three label versions on the original dev DBs:
        #   SQL       Arcwise-corrected
        #   SQL_mini  the SQL it replaced (the file's own original_SQL when present, else SQL):
        #             the label-only "before" (same wording/evidence)
        #   SQL_dev   dev_20240627 dev.json SQL: an EARLIER release; wording/evidence may differ
        dev = {str(d["question_id"]): d for d in json.load(open(DEV_JSON))}
        A = json.load(open(ARCWISE_JSON))
        rows = []
        for a in A:
            r = dict(a)
            r["key"] = f"a{a['question_id']}"
            r["question_id"] = int(a["question_id"])
            r["SQL_dev"] = dev[str(a["question_id"])]["SQL"]
            r["SQL_mini"] = a.get("original_SQL") or a["SQL"]
            r["difficulty"] = dev[str(a["question_id"])].get("difficulty")
            r["db"] = db_path(DEV_DB_ROOT, a["db_id"])
            rows.append(r)
        return rows
    raise ValueError(name)
