"""Extract the CKM-5 variable list from mimicdb NHANES v2 (per cycle), then merge.

Flow per cycle: POST /api/nhanes/v2/createSubject  ->  GET /api/nhanes/v2/extractValue/download
"""
import json, os, time, urllib.parse
import mimicdb_client as mc

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nhanes_out")
os.makedirs(OUT, exist_ok=True)

CYCLE_LETTER = {1999: "", 2001: "_b", 2003: "_c", 2005: "_d", 2007: "_e",
                2009: "_f", 2011: "_g", 2013: "_h", 2015: "_i", 2017: "_j"}
CYCLE_LABEL = {1999: "1999-2000", 2001: "2001-2002", 2003: "2003-2004", 2005: "2005-2006",
               2007: "2007-2008", 2009: "2009-2010", 2011: "2011-2012", 2013: "2013-2014",
               2015: "2015-2016", 2017: "2017-2018"}

# base component -> variables wanted (resolved per cycle by scanning the option tree)
PLAN = {
    "demo":    ["RIDAGEYR", "RIAGENDR", "RIDRETH1", "RIDRETH3", "DMDEDUC2", "INDFMPIR",
                "RIDEXPRG", "SDMVPSU", "SDMVSTRA", "WTINT2YR", "WTMEC2YR", "WTMEC4YR",
                "WTSAF2YR", "WTSSCB2Y", "WTSSCB4Y"],
    "bmx":     ["BMXHT", "BMXWT", "BMXBMI", "BMXWAIST"],
    "whq":     ["WHD010", "WHD020"],
    "bpx":     ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"],
    "bpxo":    ["BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3"],
    "bpq":     ["BPQ020", "BPQ040A", "BPQ090D", "BPQ100D"],
    "diq":     ["DIQ010", "DIQ050", "DIQ070"],
    "glu":     ["LBXGLU"],
    "ghb":     ["LBXGH"],
    "tchol":   ["LBXTC"],
    "hdl":     ["LBDHDD", "LBXHDD", "LBDHDL"],
    "trigly":  ["LBXTR"],
    "biopro":  ["LBXSCR", "LBDSCR", "LBXSUA"],
    "sscard":  ["SSCYST"],
    "alb_cr":  ["URXUMA", "URXUCR", "URDACT"],
    "lab16":   ["URXUMA", "URXUCR"],
    "crp":     ["LBXCRP"],
    "hscrp":   ["LBXHSCRP"],
    "kiq_u":   ["KIQ025"],
    "smq":     ["SMQ020", "SMQ040"],
    "mcq":     ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"],
    "lexab":   ["LEXLABPI", "LEXRABPI"],
}


def load_options():
    return json.load(open("nhanes_options.json", encoding="utf-8"))


def resolve(year_key, options):
    """Return {component: [vars]} for one cycle, dropping vars absent from that cycle."""
    comps = options[year_key]
    # variable -> list of component labels that contain it
    index = {}
    for c in comps:
        for ch in c.get("children", []):
            index.setdefault(ch["value"], []).append(c["label"])
    resolved, missing, used = {}, [], set()
    # urine albumin / creatinine must come from the same lab file (URXUMA lives in it)
    urine_comp = next((c["label"] for c in comps if any(ch["value"] == "URXUMA" for ch in c["children"])), None)
    if urine_comp:
        have = {ch["value"] for c in comps if c["label"] == urine_comp for ch in c["children"]}
        for v in ["URXUMA", "URXUCR", "URDACT"]:
            if v in have:
                resolved.setdefault(urine_comp, []).append(v)
                used.add(v)
    for base, variables in PLAN.items():
        if base in ("alb_cr", "lab16"):
            continue
        for v in variables:
            cands = index.get(v)
            if not cands or v in used:      # a variable may only appear once per cycle
                continue
            # prefer a component whose name starts with the base (e.g. bpx_j, hdl_d)
            pick = next((c for c in cands if c == base or c.startswith(base + "_")), cands[0])
            resolved.setdefault(pick, []).append(v)
            used.add(v)
    for base, variables in PLAN.items():
        for v in variables:
            if v not in index:
                missing.append(f"{base}:{v}")
    return resolved, missing


def fetch_cycle(year, token, options, size=20000):
    year_key = f"year{year}"
    resolved, missing = resolve(year_key, options)
    items = []
    for comp, variables in resolved.items():
        for v in variables:
            items.append({"name": v, "fullName": [comp, v], "disabled": False,
                          "nullAble": True, "value": [-1e9, 1e9]})
    payload = {"queryItemMap": {year_key: items}, "orItemMap": {}}
    st, body = mc.request("/api/nhanes/v2/createSubject", "POST", payload, token, timeout=180)
    if st != 200:
        raise RuntimeError(f"createSubject {year}: {st} {body[:300]!r}")
    sql = json.dumps({"queryItemMap": {year_key: items}}, ensure_ascii=False)
    q = urllib.parse.urlencode({"page": 1, "size": size, "sql": sql})
    st, body = mc.request("/api/nhanes/v2/extractValue/download?" + q, "GET", None, token, timeout=900)
    if st != 200:
        raise RuntimeError(f"download {year}: {st} {body[:300]!r}")
    path = os.path.join(OUT, f"nhanes_{year}.csv")
    open(path, "wb").write(body)
    ncols = body.decode("utf-8-sig", "replace").splitlines()[0].count(",") + 1
    return path, len(items), ncols, missing


if __name__ == "__main__":
    token = mc.load_token()
    options = load_options()
    years = [1999, 2001, 2003, 2005, 2007, 2009, 2011, 2013, 2015, 2017]
    report = []
    for y in years:
        t0 = time.time()
        path, nitems, ncols, missing = fetch_cycle(y, token, options)
        rows = sum(1 for _ in open(path, encoding="utf-8-sig")) - 1
        dt = round(time.time() - t0, 1)
        print(f"{CYCLE_LABEL[y]:>10}  vars={nitems:3d}  cols={ncols:3d}  rows={rows:6d}  {dt:5.1f}s  missing={missing}")
        report.append({"cycle": CYCLE_LABEL[y], "year": y, "requested": nitems, "cols": ncols,
                       "rows": rows, "missing": missing, "file": path})
        time.sleep(1)
    json.dump(report, open(os.path.join(OUT, "extract_report.json"), "w"), ensure_ascii=False, indent=1)
