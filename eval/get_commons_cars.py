"""Fetch openly licensed photos of cars seen on Indian roads from Wikimedia Commons, for eval/carmodel_eval.py.

Writes data/carmodels/commons/<Brand>/<Model>/*.jpg (about 500 px wide) and credits.jsonl, which holds the author and
licence each photo needs when it is shown or shared. Only free licences are hosted on Commons. At most four connections.
usage: python -I eval/get_commons_cars.py [photos per model]
"""
import html, json, random, re, subprocess, sys, time, urllib.parse
from pathlib import Path
OUT, MOST = Path("data/carmodels/commons"), int(sys.argv[1]) if len(sys.argv) > 1 else 45
# brand -> model -> name prefixes of Commons categories. Subcategories (generations) are included.
CARS = {
    "Maruti Suzuki": {"800": ["Maruti 800"], "Alto": ["Maruti Suzuki Alto", "Suzuki Alto (RF)", "Suzuki Alto (HA25)", "Suzuki Alto K10"],
                      "Baleno": ["Suzuki Baleno (2015)", "Suzuki Baleno (2022)"], "Brezza": ["Suzuki Vitara Brezza", "Suzuki Brezza"],
                      "Celerio": ["Suzuki Celerio"], "Ciaz": ["Suzuki Ciaz"], "Dzire": ["Maruti Dzire", "Maruti Swift DZire", "Suzuki Dzire", "Suzuki Swift Dzire"],
                      "Eeco": ["Maruti Eeco"], "Ertiga": ["Suzuki Ertiga"], "Esteem": ["Maruti 1000/Esteem"], "Gypsy": ["Maruti Gypsy"],
                      "Ignis": ["Suzuki Ignis (2016)", "Suzuki Ignis"], "Omni": ["Maruti Omni"], "Ritz": ["Maruti Ritz", "Suzuki Splash"],
                      "S-Presso": ["Suzuki S-Presso"], "Swift": ["Maruti Swift (2005)", "Suzuki Swift (2004)", "Suzuki Swift (2010)", "Suzuki Swift (2017)", "Suzuki Swift (2023)"],
                      "Wagon R": ["Maruti Wagon R", "Maruti Suzuki Wagon R"], "Zen": ["Maruti Zen"]},
    "Hyundai": {"Accent": ["Hyundai Accent (LC)", "Hyundai Accent (X3)"], "Creta": ["Hyundai Creta"], "Eon": ["Hyundai Eon"], "Grand i10": ["Hyundai Grand i10", "Hyundai i10 (BA)", "Hyundai i10 (IA)"],
                "i10": ["Hyundai i10 (PA)"], "i20": ["Hyundai i20 (PB)", "Hyundai i20 (GB)", "Hyundai i20 (IB)", "Hyundai i20 (BC3)"], "Santro": ["Hyundai Santro", "Hyundai Atos"],
                "Venue": ["Hyundai Venue"], "Verna": ["Hyundai Verna", "Hyundai Accent (RB)", "Hyundai Accent (HC)", "Hyundai Accent (MC)"], "Xcent": ["Hyundai Xcent"]},
    "Tata": {"Altroz": ["Tata Altroz"], "Bolt": ["Tata Bolt"], "Harrier": ["Tata Harrier"], "Hexa": ["Tata Hexa"], "Indica": ["Tata Indica"], "Indigo": ["Tata Indigo"],
             "Nano": ["Tata Nano"], "Nexon": ["Tata Nexon"], "Punch": ["Tata Punch"], "Safari": ["Tata Safari"], "Sumo": ["Tata Sumo"], "Tiago": ["Tata Tiago"], "Tigor": ["Tata Tigor"], "Zest": ["Tata Zest"]},
    "Mahindra": {"Bolero": ["Mahindra Bolero"], "KUV100": ["Mahindra KUV100"], "Scorpio": ["Mahindra Scorpio"], "Thar": ["Mahindra Thar"], "TUV300": ["Mahindra TUV300"], "XUV300": ["Mahindra XUV300", "Mahindra XUV 3XO"],
                 "XUV500": ["Mahindra XUV500"], "XUV700": ["Mahindra XUV700"], "Xylo": ["Mahindra Xylo"]},
    "Toyota": {"Corolla": ["Toyota Corolla (E140)", "Toyota Corolla (E170)", "Toyota Corolla (E120)"], "Etios": ["Toyota Etios"], "Fortuner": ["Toyota Fortuner"], "Innova": ["Toyota Innova"], "Glanza": ["Toyota Glanza"]},
    "Honda": {"Amaze": ["Honda Amaze"], "Brio": ["Honda Brio"], "City": ["Honda City (2008)", "Honda City (2013)", "Honda City (2002)", "Honda City (2019)", "Honda City"], "Civic": ["Honda Civic (eighth generation)", "Honda Civic (2005)"], "Jazz": ["Honda Jazz"], "WR-V": ["Honda WR-V"]},
    "Ford": {"EcoSport": ["Ford EcoSport"], "Endeavour": ["Ford Everest"], "Figo": ["Ford Figo"], "Ikon": ["Ford Ikon"]},
    "Renault": {"Duster": ["Renault Duster"], "Kiger": ["Renault Kiger"], "Kwid": ["Renault Kwid"], "Triber": ["Renault Triber"]},
    "Volkswagen": {"Polo": ["Volkswagen Polo V"], "Vento": ["Volkswagen Vento", "Volkswagen Polo Sedan"]},
    "Skoda": {"Octavia": ["Škoda Octavia II", "Škoda Octavia III"], "Rapid": ["Škoda Rapid (India)", "Škoda Rapid"], "Superb": ["Škoda Superb II", "Škoda Superb III"]},
    "Kia": {"Carens": ["Kia Carens (KY)"], "Seltos": ["Kia Seltos"], "Sonet": ["Kia Sonet"]},
    "Chevrolet": {"Beat": ["Chevrolet Beat", "Chevrolet Spark (M300)"], "Cruze": ["Chevrolet Cruze (J300)"], "Spark": ["Chevrolet Spark (M200)"], "Tavera": ["Chevrolet Tavera"]},
    "Nissan": {"Magnite": ["Nissan Magnite"], "Micra": ["Nissan Micra (K13)", "Nissan Micra K13"], "Sunny": ["Nissan Sunny (N17)", "Nissan Almera (N17)"], "Terrano": ["Nissan Terrano (India)"]},
    "MG": {"Hector": ["MG Hector", "Baojun 530"]}, "Jeep": {"Compass": ["Jeep Compass (MP)"]},
    "Datsun": {"Go": ["Datsun Go"], "redi-GO": ["Datsun redi-GO"]}, "Fiat": {"Linea": ["Fiat Linea"], "Punto": ["Fiat Grande Punto"]},
    "Hindustan": {"Ambassador": ["Hindustan Ambassador"]},
}
SKIP = re.compile(r"interior|dashboard|cockpit|engine|motor|logo|badge|wheel|seat|innen|brochure|map|police.*badge|rally|racing|toy|model car|steering|trunk|boot space", re.I)


def curl(url):
    for n in range(6):
        r = subprocess.run(["curl", "-sS", "-L", "-m", "40", "-w", "\n%{http_code}", "-A", "open-dataset-fetch/1.0", url], capture_output=True).stdout
        body, _, code = r.rpartition(b"\n")
        if code == b"200": return body
        if code == b"404": return None
        time.sleep(10 * (n + 1) if code in (b"429", b"503") else 2)
    return None


def save(jobs):
    """Download {file: url} over at most four connections, trying what is missing again."""
    for n in range(5):
        left = {f: u for f, u in jobs.items() if not f.exists()}
        if not left: return
        time.sleep(8 * n)
        cfg = "".join(f'url = "{u}"\noutput = "{f.as_posix()}.part"\n' for f, u in left.items())
        subprocess.run(["curl", "-sS", "-f", "-L", "-m", "120", "-Z", "--parallel-max", "4", "-A", "open-dataset-fetch/1.0", "-K", "-"], input=cfg.encode(), capture_output=True)
        for f in left:
            t = f.with_name(f.name + ".part")
            if t.exists() and t.read_bytes()[-2:] == b"\xff\xd9": t.replace(f)
            else: t.unlink(missing_ok=True)


def api(**p):
    r = curl("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({"format": "json", "action": "query", "maxlag": 5, **p}))
    try: return json.loads(r).get("query", {})
    except (TypeError, ValueError): return {}


def photos(prefix):
    """Photos in the Commons categories starting with this name and their subcategories, as {page id: (title, info)}."""
    got = {}
    for c in api(list="allcategories", acprefix=prefix, aclimit=6).get("allcategories", []):
        if SKIP.search(c["*"]): continue
        q = api(generator="search", gsrsearch=f'deepcat:"{c["*"]}" filetype:bitmap', gsrnamespace=6, gsrlimit=50, prop="imageinfo",
                iiprop="url|extmetadata|user", iiurlwidth=500, iiextmetadatafilter="LicenseShortName|Artist")
        got |= {p["pageid"]: (p["title"], p["imageinfo"][0]) for p in q.get("pages", {}).values() if p.get("imageinfo") and "thumburl" in p["imageinfo"][0]
                and p["imageinfo"][0].get("extmetadata") and "LicenseShortName" in p["imageinfo"][0]["extmetadata"]}
    return {k: v for k, v in got.items() if v[0].lower().endswith((".jpg", ".jpeg")) and not SKIP.search(v[0])}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    credits = open(OUT / "credits.jsonl", "a", encoding="utf-8")
    for brand, models in CARS.items():
        for model, prefixes in models.items():
            d = OUT / brand / model; d.mkdir(parents=True, exist_ok=True)
            if (d / "done").exists(): continue
            found = {}
            for p in prefixes: found |= photos(p)
            ids = sorted(found); random.Random(0).shuffle(ids)
            jobs = {d / f"{i}.jpg": found[i] for i in ids[:MOST]}
            save({f: info["thumburl"] for f, (_, info) in jobs.items()})
            for f, (title, info) in jobs.items():
                if not f.exists(): continue
                meta = {k: re.sub(r"<[^>]+>", "", html.unescape(str(v["value"]))).strip() for k, v in info["extmetadata"].items()}
                credits.write(json.dumps({"file": f"{brand}/{model}/{f.name}", "title": title, "user": info.get("user"), "page": info.get("descriptionurl"), **meta}, ensure_ascii=False) + "\n")
            credits.flush(); (d / "done").touch(); print(brand, model, sum(f.exists() for f in jobs), "of", len(found), flush=True)


if __name__ == "__main__":
    main()
