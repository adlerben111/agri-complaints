"""Light-weight entity extraction from complaint text (regex; no model needed)."""
import re

ORDER = re.compile(r"ORD-\d+", re.I)
DAYS = re.compile(r"(\d+)\s*(?:days?|d)\b", re.I)
DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
EXPECTED_RECEIVED = re.compile(r"expected\s+(\d+)\s+but\s+received\s+(?:only\s+)?(\d+)", re.I)
MISSING_UNITS = re.compile(r"missing\s+(\d+)\s+units?", re.I)
PRODUCTS = ["fresh strawberries", "organic apples", "bell peppers", "cantaloupe", "garlic", "carrots", "potatoes", "cucumbers",
            "cherries", "lemons", "bananas", "raspberries", "grapes", "peaches", "broccoli", "avocados", "spinach", "pears",
            "oranges", "blueberries", "mangoes", "tomatoes", "onions", "watermelons", "limes", "lettuce", "pineapples", "kale", "asparagus"]


def extract_entities(text: str) -> dict:
    t = text or ""
    e = {}
    if m := ORDER.search(t): e["order_id"] = m.group().upper()
    days = [int(x) for x in DAYS.findall(t)]
    if days: e["days"] = max(days)
    if m := DATE.search(t): e["mentioned_date"] = m.group(1)
    money = [float(x.replace(",", "")) for x in MONEY.findall(t)]
    if len(money) >= 2:
        e["quoted_amount"], e["charged_amount"] = money[0], money[1]
        if money[0] > 0: e["price_diff_pct"] = round(100 * (money[1] - money[0]) / money[0], 1)
    elif money: e["amount"] = money[0]
    if m := EXPECTED_RECEIVED.search(t):
        e["units_expected"], e["units_received"] = int(m.group(1)), int(m.group(2))
        e["units_missing"] = e["units_expected"] - e["units_received"]
        e["missing_pct"] = round(100 * e["units_missing"] / max(1, e["units_expected"]), 1)
    elif m := MISSING_UNITS.search(t): e["units_missing"] = int(m.group(1))
    low = t.lower()
    for p in PRODUCTS:
        if p in low: e["product"] = p; break
    return e
