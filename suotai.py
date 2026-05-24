"""
suotai.py  ·  suomen taivutus
==============================
a small derivational engine for Finnish nominal inflection.

generates the 51 Kotus declension types using a single suffix paradigm
and a short ordered rule block operating over two abstract underlying
representations: a vowel stem (Vstem) and a consonant stem (Cstem).

lexical entries
---------------
a word is stored as a Noun with:
    Vstem  – abstract vowel stem
    Cstem  – abstract consonant stem (where it exists)
    grad   – consonant gradation direction: "direct" | "inverse" | None
    nom    – nominative singular source: "V" (Vstem) | "C" (Cstem)

archiphonemes used in underlying representations
------------------------------------------------
    A   a or ä     (resolved by vowel harmony)
    O   o or ö     (resolved by vowel harmony)
    U   u or y     (resolved by vowel harmony)
    E   alternating e  (undergoes final raising or deletion before I)
    I   derived i      (triggers i-formation, assibilation, and glide formation)
    ∅   null phoneme   (created by k-deletion in gradation)

rule block
----------
    A i-stem formation
        A1  i insertion (before plural I):
                long V shortens
                ie → e | uo → o | yö → ö
                a → o (if first vowel is a/e/i), else ∅
                E → ∅ | ä → ∅
                i → e
        A2  assibilation:  t → s before I
    B consonant gradation:  strong ↔ weak, conditioned by syllable closure
    C realisation adjustments
        C1  vowel harmony:  A/O/U → back or front variant per stem vowels
        C2  glide formation:  I → j between vowels
"""

import re
from dataclasses import dataclass

# ── phonological sets ──────────────────────────────────────────────────────

A = set("aä")
O = set("oö")
U = set("uy")
V = set("aeiouäöyAOUEI")
C = set("bcdfghjklmnpqrstvwxz")

# ── derivation trace ───────────────────────────────────────────────────────

TRACE: list[tuple[str, str, str]] = []

def _log(rule: str, note: str, result: str) -> None:
    """record a rule application (suppressed when the surface form is unchanged)."""
    if TRACE and result == TRACE[-1][2]:
        return
    TRACE.append((rule, note, result))

def clear_trace() -> None:
    """reset the derivation trace."""
    TRACE.clear()

# ── lexical entry ──────────────────────────────────────────────────────────

@dataclass
class Noun:
    """lexical entry for a Finnish noun."""
    gloss: str
    Vstem: str
    Cstem: str = None   # consonant stem, if any
    grad:  str = None   # gradation direction: "direct" | "inverse" | None
    nom:   str = "V"    # nominative source: "V" (Vstem) | "C" (Cstem)

# ── rule block A: i-stem formation ─────────────────────────────────────────


def _first_vowel(stem: str) -> str | None:
    """return the first vowel of stem, or None."""
    return next((ch for ch in stem if ch in V), None)

def insert_i(stem: str) -> str:
    """A1 — derive the plural i-stem by applying i-formation to the Vstem."""
    if not (stem and stem[-1] in V):
        return stem + "I"

    last = stem[-1]

    if len(stem) >= 2 and stem[-2] == last:
        result = stem[:-1] + "I"
        _log("A1", f"long {last+last!r} → {last!r} before plural -I", result)
        return result
    
    if len(stem) >= 2 and stem[-2:] in ("ie", "uo", "yö"):
        result = stem[:-2] + last + "I"
        _log("A1", f"diphthong {stem[-2:]} readjusted to {last!r} before plural -I", result)
        return result

    if last == "a":
        fv = _first_vowel(stem)
        if fv in ("a", "e", "i"):
            result = stem[:-1] + "oI"
            _log("A1", f"a → o before plural -I (first stem vowel is {fv!r})", result)
        else:
            result = stem[:-1] + "I"
            _log("A1", f"a → ∅ before plural -I (first stem vowel is {fv!r})", result)
        return result
    
    if last == "E":
        result = stem[:-1] + "I"
        _log("A1", "alternating E → ∅ before plural -I", result)
        return result

    if last == "ä":
        result = stem[:-1] + "I"
        _log("A1", "ä → ∅ before plural -I", result)
        return result

    if last == "i":
        result = stem[:-1] + "eI"
        _log("A1", "i → e before plural -I", result)
        return result

def apply_assibilation(stem: str) -> str:
    """A2 — assibilate t → s before I."""
    if "tI" in stem:
        result = stem.replace("tI", "sI")
        _log("A2", "t → s before I (assibilation)", result)
        return result
    return stem

def i_stem(stem: str) -> str:
    """derive the plural i-stem by applying A1 and A2 to the Vstem."""
    result = insert_i(stem)
    result = apply_assibilation(result)
    return result

# ── rule block B: consonant gradation ──────────────────────────────────────

grad_pairs: dict[str, str] = {      # strong → weak
    "pp": "p",  "tt": "t",  "kk": "k",
    "bb": "b",  "gg": "g",
    "p":  "v",  "t":  "d",
    "mp": "mm", "nt": "nn", "lt": "ll", "rt": "rr",
    "nk": "ng",
}
inverse_pairs: dict[str, str] = {v: k for k, v in grad_pairs.items()}

def _find_grad_site(stem: str) -> tuple[int, int] | None:
    """
    locate the consonant cluster immediately before the final vowel nucleus.
    Returns (start, end) indices, or None for monosyllabic stems or stems
    with no pre-final cluster.
    """
    i = len(stem) - 1
    while i >= 0 and stem[i] in V:      # skip final nucleus
        i -= 1
    end = i + 1
    while i >= 0 and stem[i] not in V:  # skip cluster
        i -= 1
    start = i + 1
    if i < 0 or start == end:
        return None
    return start, end

def apply_grad(stem: str, suffix: str, direction: str | None) -> str:
    """B1 — apply consonant gradation to the final-syllable cluster."""
    site = _find_grad_site(stem)
    if site is None or direction is None:
        return stem + suffix

    start, end = site
    before, cluster, after = stem[:start], stem[start:end], stem[end:]
    original = cluster

    if direction == "direct":                        # strong → weak
        if re.match(r"[hlr]k$", cluster) and after[:1] in ("e", "E"):
            cluster = cluster[0] + "j"
        elif cluster == "k" and before.endswith("U") and after.startswith("U"):
            cluster = "v"
        elif cluster == "k":
            cluster = "∅"
        else:
            cluster = grad_pairs.get(cluster, cluster)

    elif direction == "inverse":                     # weak → strong
        if re.match(r"[hlr]j$", cluster) and after[:1] in ("e", "E"):
            cluster = cluster[0] + "k"
        elif cluster == "v" and before.endswith("U") and after.startswith("U"):
            cluster = "k"
        elif cluster == "∅":
            cluster = "k"
        else:
            cluster = inverse_pairs.get(cluster, cluster)

    result = before + cluster + after + suffix
    if cluster != original:
        _log("B1", f"{direction} gradation: {original!r} → {cluster!r} before -{suffix}", result)
    return result

# ── rule block C: realisation adjustments ──────────────────────────────────

def raise_final_e(stem: str) -> str:
    """C1 — raise word-final E to I."""
    if stem.endswith("E"):
        result = stem[:-1] + "I"
        result = apply_assibilation(result)
        _log("C1", "word-final E raised to I", result)
        return result
    return stem

def apply_vowel_harmony(stem: str) -> str:
    """C2 — realise archiphonemes A/O/U according to stem-vowel backness."""
    if any(v in stem for v in "aou"):
        result = stem.replace("A", "a").replace("O", "o").replace("U", "u")
        _log("C2", "back-vowel harmony: A → a, O → o, U → u", result)
    else:
        result = stem.replace("A", "ä").replace("O", "ö").replace("U", "y")
        _log("C2", "front-vowel harmony: A → ä, O → ö, U → y", result)
    return result

def apply_glide_formation(stem: str) -> str:
    """C3 — realise I as glide j between vowels."""
    result = re.sub(r"(?<=[aeiouäöyAOUEI])[iI](?=[aeiouäöyAOUEI])", "j", stem)
    if result != stem:
        _log("C3", "I → j between vowels (glide formation)", result)
    return result

def realise(stem: str) -> str:
    """realise the surface form by applying A2 → B2 → C1 → C2) to produce the surface form."""
    result = raise_final_e(stem)
    result = apply_vowel_harmony(result)
    result = apply_glide_formation(result)
    return result.replace("E", "e").replace("I", "i").replace("∅", "")

# ── case inflection ────────────────────────────────────────────────────────

def _sg(label: str, n: Noun, suffix: str) -> str:
    """common singular pattern: log Vstem + suffix, apply gradation, realise."""
    result = apply_grad(n.Vstem, suffix, n.grad)
    _log(label, f"Vstem {n.Vstem!r} + -{suffix}", result)
    return realise(result)

def _pl(label: str, n: Noun, suffix: str) -> str:
    """common plural pattern: build i-stem, log i-stem + suffix, apply gradation, realise."""
    stem = i_stem(n.Vstem)
    result = apply_grad(stem, suffix, n.grad)
    _log(label, f"i-stem {stem!r} + -{suffix}", result)
    return realise(result)

# singular

def nom_sg(n: Noun) -> str:
    if n.nom == "C":
        _log("NOM.SG", f"nominative taken from Cstem {n.Cstem!r}", n.Cstem)
        return realise(n.Cstem)
    if n.Vstem.endswith("se"):
        result = n.Vstem[:-2] + "nen"
        _log("NOM.SG", "Vstem-final -se readjusted to -nen", result)
    else:
        result = n.Vstem
        _log("NOM.SG", f"nominative taken from Vstem {n.Vstem!r}", result)
    return realise(result)

def ptv_sg(n: Noun) -> str:
    if n.Cstem:
        result = n.Cstem + "tA"
        _log("PTV.SG", f"Cstem {n.Cstem!r} + -tA", result)
    elif n.Vstem[-1] in V and n.Vstem[-2] in V:
        result = n.Vstem + "tA"
        _log("PTV.SG", f"Vstem {n.Vstem!r} + -tA", result)
    else:
        result = n.Vstem + "A"
        _log("PTV.SG", f"Vstem {n.Vstem!r} + -A", result)
    return realise(result)

def ill_sg(n: Noun) -> str:
    last = n.Vstem[-1]
    result = n.Vstem + last + "n"
    _log("ILL.SG", f"illative -Vn: copy final vowel {last!r} and add -n", result)
    return realise(result)

def ess_sg(n: Noun) -> str:
    result = n.Vstem + "na"
    _log("ESS.SG", f"essive -na: add -na to Vstem {n.Vstem!r}", result)
    return realise(result)

def gen_sg(n: Noun) -> str:  return _sg("GEN.SG", n, "n")
def ine_sg(n: Noun) -> str:  return _sg("INE.SG", n, "ssA")
def ela_sg(n: Noun) -> str:  return _sg("ELA.SG", n, "stA")
def ade_sg(n: Noun) -> str:  return _sg("ADE.SG", n, "llA")
def abl_sg(n: Noun) -> str:  return _sg("ABL.SG", n, "ltA")
def all_sg(n: Noun) -> str:  return _sg("ALL.SG", n, "lle")
def tra_sg(n: Noun) -> str:  return _sg("TRA.SG", n, "ksi")
def abe_sg(n: Noun) -> str:  return _sg("ABE.SG", n, "ttA")

# plural

def nom_pl(n: Noun) -> str:
    _log("NOM.PL", f"Vstem {n.Vstem!r} + plural -t (with gradation)", n.Vstem + "t")
    return realise(apply_grad(n.Vstem, "t", n.grad))

def gen_pl(n: Noun) -> str:
    stem = i_stem(n.Vstem)
    result = stem + "en"
    _log("GEN.PL", f"i-stem {stem!r} + genitive plural -en (no gradation)", result)
    return realise(result)

def ptv_pl(n: Noun) -> str:
    stem = i_stem(n.Vstem)
    result = stem + "A"
    _log("PTV.PL", f"i-stem {stem!r} + partitive plural -A (no gradation)", result)
    return realise(result)

def ill_pl(n: Noun) -> str:
    stem = i_stem(n.Vstem)
    if len(stem) >= 2 and stem[-2] in V:
        result = stem + "hin"
        _log("ILL.PL", f"i-stem ends in diphthong → illative plural -hin: {stem!r} + -hin", result)
    else:
        result = stem + "in"
        _log("ILL.PL", f"i-stem ends in C+i → illative plural -in: {stem!r} + -in", result)
    return realise(result)

def ine_pl(n: Noun) -> str:  return _pl("INE.PL", n, "ssA")
def ela_pl(n: Noun) -> str:  return _pl("ELA.PL", n, "stA")
def ade_pl(n: Noun) -> str:  return _pl("ADE.PL", n, "llA")
def abl_pl(n: Noun) -> str:  return _pl("ABL.PL", n, "ltA")
def all_pl(n: Noun) -> str:  return _pl("ALL.PL", n, "lle")
def ess_pl(n: Noun) -> str:  return _pl("ESS.PL", n, "nA")
def tra_pl(n: Noun) -> str:  return _pl("TRA.PL", n, "ksi")
def abe_pl(n: Noun) -> str:  return _pl("ABE.PL", n, "ttA")
def ins_pl(n: Noun) -> str:  return _pl("INS.PL", n, "n")

# ── paradigm ───────────────────────────────────────────────────────────────

# (abbreviation, full name, sg function, pl function)
# sg function is None for results with no singular
resultS: list[tuple[str, str]] = [
    ("nom", "nominative"),
    ("gen", "genitive"),
    ("ptv", "partitive"),
    ("ine", "inessive"),
    ("ela", "elative"),
    ("ill", "illative"),
    ("ade", "adessive"),
    ("abl", "ablative"),
    ("all", "allative"),
    ("ess", "essive"),
    ("tra", "translative"),
    ("abe", "abessive"),
    ("ins", "instructive"),
]

_result_FNS: dict[str, tuple] = {
    "nom": (nom_sg, nom_pl),
    "gen": (gen_sg, gen_pl),
    "ptv": (ptv_sg, ptv_pl),
    "ine": (ine_sg, ine_pl),
    "ela": (ela_sg, ela_pl),
    "ill": (ill_sg, ill_pl),
    "ade": (ade_sg, ade_pl),
    "abl": (abl_sg, abl_pl),
    "all": (all_sg, all_pl),
    "ess": (ess_sg, ess_pl),
    "tra": (tra_sg, tra_pl),
    "abe": (abe_sg, abe_pl),
    "ins": (None,   ins_pl),    # instructive has no singular
}

def paradigm(n: Noun) -> dict[str, dict[str, str | None]]:
    """return the full inflectional paradigm as {result: {"sg": form, "pl": form}}."""
    result = {}
    for abbr, _ in resultS:
        sg_fn, pl_fn = _result_FNS[abbr]
        result[abbr] = {
            "sg": sg_fn(n) if sg_fn else None,
            "pl": pl_fn(n) if pl_fn else None,
        }
    return result

def print_paradigm(n: Noun) -> None:
    """pretty-print the full inflectional paradigm of a noun."""
    table = paradigm(n)
    name_w = max(len(name) for _, name in resultS)
    rule = "─" * (name_w + 34)
    print(f"\n  {n.gloss}  ({n.Vstem})")
    print(f"  {rule}")
    print(f"  {'result':<{name_w}}   {'singular':<16}  {'plural'}")
    print(f"  {rule}")
    for abbr, name in resultS:
        sg = table[abbr]["sg"] or "—"
        pl = table[abbr]["pl"] or "—"
        print(f"  {name:<{name_w}}   {sg:<16}  {pl}")
    print()

def explain(n: Noun, fn) -> str:
    """
    derive one form, print the step-by-step rule trace, and return the surface form.

    Usage:
        explain(talo, gen_sg)   # show how the genitive singular is derived
    """
    clear_trace()
    form = fn(n)
    label = fn.__name__.replace("_", ".", 1).upper()
    print(f"\n  {label}: {form!r}  ({n.gloss})")
    if TRACE:
        rule_w = max(len(r) for r, _, _ in TRACE)
        note_w = max(len(note) for _, note, _ in TRACE)
        print(f"  {'─' * (rule_w + note_w + 10)}")
        for rule, note, result in TRACE:
            print(f"    {rule:<{rule_w}}  {note:<{note_w}}  →  {result}")
    print()
    return form
