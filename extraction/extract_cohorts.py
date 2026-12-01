"""Extract the four cohort libraries (CLHLS / CHARLS / HRS / SHARE) from mimicdb."""
import json, os, re, time, urllib.parse
import pandas as pd
import mimicdb_client as mc

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cohort_out")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- variable maps
# (table, var) selections per library/wave are derived from Chinese labels mined
# from the site's own curated lists, plus name patterns for labs / anthropometry.
CN = {}
for it in json.load(open("curated_cn.json", encoding="utf-8")):
    CN[(it["table"], it["var"])] = it["name"]

# dimension -> Chinese keyword fragments
CN_KEYS = {
    "htn": ["高血压"],
    "dm": ["糖尿病"],
    "heart": ["心脏病", "冠心病", "心梗", "心肌梗塞"],
    "stroke": ["中风", "卒中"],
    "kidney": ["肾病", "肾炎", "肾功能"],
    "chol": ["胆固醇", "血脂"],
    "smoke": ["吸烟", "抽烟"],
    "drink": ["饮酒", "喝酒"],
    "edu": ["教育", "学历", "上学"],
    "sex": ["性别"],
    "age": ["年龄", "出生"],
    "height": ["身高"],
    "weight": ["体重"],
    "waist": ["腰围"],
    "sbp": ["收缩压"],
    "dbp": ["舒张压"],
    "med_bp": ["降压"],
    "med_dm": ["降糖"],
    "med_lipid": ["降脂", "调脂"],
    "death": ["死亡", "去世", "存活"],
}

# name patterns for numeric/lab variables (case-insensitive)
NAME_KEYS = {
    "age": [r"^age$", r"age_int", r"^trueage$", r"r13agey_e", r"^agey"],
    "sex": [r"^ragender$", r"^gender$", r"^female$", r"^dn042_$", r"^ba000_w2"],
    "edu": [r"^raedyrs$", r"^dn010_$", r"edu", r"^bd001"],
    "anthro": [r"bmi", r"^qi002$", r"^ql002$", r"^qm002$", r"^ph012_$", r"^ph013_$",
               r"^px0", r"^pb0", r"height", r"weight", r"waist"],
    "bp": [r"^qa00[3-9]", r"^qa01[0-2]", r"sbp", r"dbp", r"^ph003_", r"^ph004_", r"^ph005_",
           r"ckm_systo", r"ckm_diasto"],
    "labs": [r"^bl_", r"pchol", r"pldlc", r"phdld", r"pglu", r"pcysc", r"pbun", r"pntbnpe",
             r"pcrp", r"pa1c", r"cho_x", r"hdl_x", r"trg_x", r"crp_x", r"a1c_x", r"cyc_x",
             r"hba1c", r"hbalc", r"^glu", r"chol", r"^hdl", r"ldl", r"^tg$", r"trig",
             r"crea", r"cysc", r"^crp", r"bnp", r"^ua$", r"uric", r"^alb", r"bun"],
    "med": [r"^rx", r"^ph011", r"med"],
    "smoke": [r"smoke", r"smk", r"^br001_$", r"^br002_$"],
    "death": [r"died", r"death", r"alive", r"^viv", r"^status", r"dth", r"radyear"],
    "weight_var": [r"weight_", r"^indv_weight", r"biomarker_weight"],
}

FULL_TABLES = {
    "charls": ["ckm", "blood", "weights", "weight", "sample_infor"],
    "hrs": ["hrs2016vbs_r", "biomk16bl_r", "hrs2018vbs_r", "biomk18bl_r", "rand"],
    "share": ["biomarker"],
    "clhls": [],
}


def plan_wave(lib, options, cap=140):
    """Pick (table, var) pairs for one wave, prioritising CN-labelled diseases then labs."""
    picked, seen = [], set()

    def add(t, v):
        if (t, v) not in seen:
            seen.add((t, v))
            picked.append((t, v))

    for g in options:                                     # whole small tables
        if g["label"].lower() in {x for x in FULL_TABLES.get(lib, [])}:
            for c in g.get("children", []):
                add(g["label"], c["value"])

    for g in options:                                     # Chinese-labelled concepts
        t = g["label"]
        for c in g.get("children", []):
            nm = CN.get((t, c["value"]), "")
            if nm and any(k in nm for dim in CN_KEYS.values() for k in dim):
                add(t, c["value"])

    for g in options:                                     # name patterns
        t = g["label"]
        if t.lower() in {x for x in FULL_TABLES.get(lib, [])}:
            continue
        for c in g.get("children", []):
            v = c["value"]
            if any(re.search(p, v, re.I) for pats in NAME_KEYS.values() for p in pats):
                add(t, v)

    return picked[:cap]


ID_KEYS = {"clhls": ["id"], "charls": ["ID"], "hrs": ["HHID", "PN"], "share": ["mergeid"]}


def fetch_wave(lib, year, options, token, batch=60):
    pairs = plan_wave(lib, options)
    # one request per source table: the server cannot join across tables in a single query
    by_table = {}
    for t, v in pairs:
        by_table.setdefault(t, []).append(v)

    frames = []
    for table, variables in by_table.items():
        for i in range(0, len(variables), batch):
            chunk = variables[i:i + batch]
            items = [{"name": v, "fullName": [table, v], "display": f"{table}/{v}",
                      "disabled": True, "nullAble": True, "value": "", "desc": "", "asName": v}
                     for v in chunk]
            payload = {"year": year, "queryItemList": items}
            st, body = mc.request(f"/api/{lib}/createSubject", "POST", payload, token, timeout=180)
            if st != 200:
                print(f"    ! createSubject {table} {st} {body[:100]!r}", flush=True)
                continue
            sql = json.dumps(payload, ensure_ascii=False)
            q = urllib.parse.urlencode({"sql": sql, "year": year, "current": 1, "size": 100000})
            st, body = mc.request(f"/api/{lib}/extractValue/download?" + q, "GET", None, token, timeout=900)
            if st != 200:
                print(f"    ! download {table} {st} {body[:100]!r}", flush=True)
                continue
            tmp = os.path.join(OUT, f"_tmp_{lib}_{year}_{len(frames)}.csv")
            open(tmp, "wb").write(body)
            df = pd.read_csv(tmp, encoding="gb18030", encoding_errors="replace", low_memory=False)
            os.remove(tmp)
            # skip many-to-many tables (spouse/sibling rosters) that break the person-level grain
            if frames and not (0.98 <= len(df) / len(frames[0]) <= 1.02):
                print(f"    {table}: skipped non-person-level table ({len(df)} rows)", flush=True)
                continue
            frames.append(df)
            print(f"    {table}: {len(chunk)} vars -> {df.shape}", flush=True)
            time.sleep(0.3)
    if not frames:
        return None
    merged = frames[0]
    for df in frames[1:]:
        keys = [k for k in ID_KEYS[lib] if k in merged.columns and k in df.columns]
        if not keys:
            print("    ! no shared id column, skipping table", flush=True)
            continue
        rest = [c for c in df.columns if c not in keys and c not in merged.columns]
        merged = merged.merge(df[keys + rest], on=keys, how="outer")
    path = os.path.join(OUT, f"{lib}_{year}.csv")
    merged.to_csv(path, index=False, encoding="utf-8-sig")
    return merged


if __name__ == "__main__":
    token = mc.load_token()
    waves = {
        "clhls": ["clhls11", "clhls14", "clhls18"],
        "charls": ["c2011", "c2015", "c2018"],
        "hrs": ["hrs2016", "hrs2018", "hrs2020"],
        "share": ["share6", "share7", "share8"],
    }
    report = []
    for lib, ys in waves.items():
        for y in ys:
            path = f"opt_{lib}_{y}.json"
            if not os.path.exists(path):
                st, b = mc.request(f"/api/{lib}/listOptions", "POST", {"years": y}, token)
                if st != 200:
                    print(f"{lib} {y}: listOptions {st}")
                    continue
                open(path, "wb").write(b)
            opts = json.load(open(path, encoding="utf-8"))
            print(f"== {lib} {y}: {len(plan_wave(lib, opts))} vars selected")
            df = fetch_wave(lib, y, opts, token)
            if df is not None:
                report.append({"library": lib, "wave": y, "rows": len(df), "cols": len(df.columns),
                               "file": f"{lib}_{y}.csv"})
    json.dump(report, open(os.path.join(OUT, "report.json"), "w"), ensure_ascii=False, indent=1)
