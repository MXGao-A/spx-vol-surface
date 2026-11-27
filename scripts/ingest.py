"""Convert packed TradingFlow query results (saved JSON) into a tidy CSV.

Packed row format: "expiry_days,C|P,strike,bid,ask,iv,oi|..." one row per (date[,symbol]).
Usage: python ingest.py out.csv result1.txt result2.txt ...
"""
import csv
import json
import sys


def parse_file(path):
    d = json.load(open(path))
    out = []
    for r in d["rows"]:
        date = r.get("date")
        sym = r.get("symbol", "SPX")
        spot = float(r["spot"])
        for rec in r["packed"].split("|"):
            t, pc, k, b, a, iv, oi = rec.split(",")
            out.append({
                "date": date, "root": sym, "spot": spot, "expiry_days": int(t),
                "put_call": pc, "strike": float(k), "bid": float(b), "ask": float(a),
                "mid": 0.5 * (float(b) + float(a)), "iv_vendor": float(iv), "oi": int(oi),
            })
    return out


def main():
    out_path, files = sys.argv[1], sys.argv[2:]
    rows = []
    for f in files:
        rows.extend(parse_file(f))
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    dates = sorted({r["date"] for r in rows})
    print(f"wrote {len(rows)} rows, {len(dates)} dates -> {out_path}")


if __name__ == "__main__":
    main()
