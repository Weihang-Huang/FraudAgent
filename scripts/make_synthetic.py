"""Generate a SMALL synthetic file pair with the same columns as the Kaggle
Sparkov data, only so the pipeline can be smoke-tested offline.  Numbers
obtained on this data mean nothing scientifically."""
import sys
import numpy as np
import pandas as pd

CATS = ["grocery_pos", "gas_transport", "shopping_net", "misc_net", "entertainment", "food_dining", "travel", "home"]


def make(n_cards, start, days, rng, fraud_rate=0.02):
    rows = []
    t0 = pd.Timestamp(start)
    for c in range(n_cards):
        lat, lon = rng.uniform(30, 47), rng.uniform(-120, -75)
        dob = pd.Timestamp("1960-01-01") + pd.Timedelta(days=int(rng.integers(0, 15000)))
        n = int(rng.integers(20, 40) * days / 30)
        times = np.sort(rng.uniform(0, days * 86400, n))
        base = rng.uniform(20, 80)
        for t in times:
            ts = t0 + pd.Timedelta(seconds=float(t))
            fraud = rng.random() < fraud_rate
            stealth = fraud and rng.random() < 0.45     # fraud that looks ordinary -> scorer is uncertain
            if fraud and not stealth:
                amt = float(rng.uniform(200, 1200)); hour_shift = rng.choice([22, 23, 0, 1, 2, 3])
                ts = ts.replace(hour=int(hour_shift)); mlat, mlon = lat + rng.uniform(-8, 8), lon + rng.uniform(-8, 8)
                cat = rng.choice(["shopping_net", "misc_net", "grocery_pos"])
            else:
                amt = float(abs(rng.normal(base, base / 2)) + 1); mlat, mlon = lat + rng.normal(0, 0.4), lon + rng.normal(0, 0.4)
                cat = rng.choice(CATS)
            rows.append(dict(trans_date_trans_time=str(ts), cc_num=1000 + c, merchant="fraud_M%d" % rng.integers(0, 60),
                             category=cat, amt=round(amt, 2), gender=rng.choice(["F", "M"]), lat=lat, long=lon,
                             city_pop=int(rng.integers(500, 500000)), dob=str(dob.date()), unix_time=int(ts.timestamp()),
                             merch_lat=mlat, merch_long=mlon, is_fraud=int(fraud), trans_num="t%d_%d" % (c, len(rows))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = sys.argv[1]
    import os
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1)
    make(150, "2019-01-01", 540, rng).to_csv(f"{out}/fraudTrain.csv")
    make(150, "2020-06-21", 190, rng).to_csv(f"{out}/fraudTest.csv")
    print("written", out)
