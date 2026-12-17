"""How each record is turned into the text we embed (plain string formatting, no ML)."""
def _clean(x, n):
    x = "" if x is None else str(x)
    return " ".join(x.replace("\r", " ").split())[:n]

def kcc_text(r):
    return _clean(f"Crop: {r['Crop']}. Farmer question: {r['q']}", 400)

def scheme_text(r):
    return _clean(f"{r['Scheme Name']}. {r['Details']} Benefits: {r['Benefits']} Eligibility: {r['Eligibility Criteria']}", 1500)
