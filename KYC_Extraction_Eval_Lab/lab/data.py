"""Made-up onboarding documents and the fields a reviewer needs from them. No real people."""
from __future__ import annotations

import random
from datetime import date, timedelta

FIELDS = ("name", "born", "country", "id", "expires")
COUNTRIES = {"France": "FR", "Germany": "DE", "Spain": "ES", "Italy": "IT", "India": "IN", "Japan": "JP", "Brazil": "BR", "Canada": "CA", "Mexico": "MX", "Kenya": "KE"}
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
START, END = "\x02", "\x03"


def _word(rng: random.Random, lo: int, hi: int) -> str:
    """Pronounceable invented names, so the model has to copy instead of memorize."""
    s = "".join(rng.choice("bcdfghklmnprstvz") + rng.choice("aeiou") for _ in range(rng.randint(lo, hi)))
    return (s + rng.choice(["", "n", "r", "s"])).capitalize()


def _show(rng: random.Random, d: date) -> str:
    return rng.choice([d.isoformat(), f"{d.day} {MONTHS[d.month - 1]} {d.year}", f"{MONTHS[d.month - 1]} {d.day}, {d.year}"])


LABELS = {"name": ["Name", "Full name", "Holder", "Client", "Customer"], "born": ["Born", "DOB", "Date of birth", "Birth date"],
          "country": ["Country", "Nationality", "Citizen of"], "id": ["No", "Doc", "Document", "ID", "Number"],
          "expires": ["Expires", "Expiry", "Valid until", "Good through"], "issued": ["Issued", "Issue date", "From"]}


def _form(f, x, rng):
    """A form with labels and order chosen at random, so the model learns to read labels and not positions."""
    lines = [f"{rng.choice(LABELS[k])}: {f[k] if k in ('name', 'id') else x[k]}" for k in rng.sample(list(LABELS), len(LABELS))]
    return rng.choice(["", "PASSPORT\n", "IDENTITY CARD\n", "RECORD\n"]) + "\n".join(lines)


BASE = [
    _form, _form, _form,
    lambda f, x, _: f"Client {f['name']}, born {x['born']}, citizen of {x['country']}. Document {f['id']} expires {x['expires']}.",
]
# Layouts the first model never saw. A second person and new labels sit close to the real answers.
NEW = [
    lambda f, x, _: f"RESIDENCE PERMIT\nOfficer: {x['other']}\nBearer: {f['name']}\nPermit: {f['id']}\nOrigin: {x['country']}\nBirth: {x['born']}\nEntry: {x['issued']}\nLapses: {x['expires']}",
    lambda f, x, _: f"Notary {x['other']} certifies that {f['name']} ({x['country']}, {x['born']}) holds licence {f['id']}, valid to {x['expires']}. Signed {x['issued']}.",
]


def sample(rng: random.Random, layouts=BASE) -> dict:
    born = date(1940, 1, 1) + timedelta(days=rng.randrange(24_000))
    issued = date(2016, 1, 1) + timedelta(days=rng.randrange(3_500))
    expires = issued + timedelta(days=rng.randrange(1_800, 3_650))
    country = rng.choice(list(COUNTRIES))
    f = {"name": f"{_word(rng, 1, 3)} {_word(rng, 2, 3)}", "born": born.isoformat(), "country": COUNTRIES[country],
         "id": "".join(rng.choices("ABCDEFGHJKLMNPRSTUVWXYZ", k=2)) + "".join(rng.choices("0123456789", k=6)), "expires": expires.isoformat()}
    x = {"born": _show(rng, born), "issued": _show(rng, issued), "expires": _show(rng, expires), "country": country, "other": f"{_word(rng, 1, 3)} {_word(rng, 2, 3)}"}
    k = rng.randrange(len(layouts))
    return {"text": layouts[k](f, x, rng), "fields": f, "layout": k, "distractors": [x["other"], issued.isoformat()]}


def target(fields: dict) -> str:
    return "|".join(fields[k] for k in FIELDS)


def parse(out: str) -> dict | None:
    parts = out.split("|")
    return dict(zip(FIELDS, parts)) if len(parts) == len(FIELDS) else None
