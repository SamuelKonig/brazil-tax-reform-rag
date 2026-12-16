"""Portuguese text normalization for lexical retrieval.

Legal Portuguese needs a bit of care:
* accents are folded ("não" == "nao") so user typos still match;
* NCM codes and percentages are kept as single tokens ("1006.40.00", "0,9");
* a light suffix stemmer merges singular/plural and common derivations
  ("alíquotas" -> "aliquot", "operações" -> "operac").
"""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = set(
    """a ao aos as à às com como da das de do dos e é em entre essa esse esta este isso já la lhe
    mais mas na nas nem no nos o os ou para pela pelas pelo pelos por qual quais que quando se
    sem ser sera serao sao foi era esta estao seu sua suas seus so sobre tambem tem um uma umas
    uns vai vao the of and""".split()
)

# Plain-language and English terms people use, mapped to the vocabulary of the law.
GLOSSARY = {
    "cashback": "devolucao personalizada baixa renda",
    "imposto do pecado": "imposto seletivo",
    "iva": "ibs cbs",
    "vat": "ibs cbs",
    "split payment": "split payment pagamento liquidacao financeira",
    "simples": "simples nacional",
    "mei": "simples nacional microempreendedor",
    "saldo credor": "saldos credores",
    "credito": "creditos apropriar",
    "aliquota zero": "reduzidas a zero",
    "transicao": "transicao 2027 2029 2033",
    "aliquota padrao": "aliquota de referencia",
    # The Constitution names the old taxes by article, not by acronym:
    # ICMS = art. 155, II; ISS = art. 156, III; IPI = art. 153, IV;
    # PIS/Cofins = art. 195, I, "b", and IV, and art. 239.
    "icms": "155 ii imposto estadual lei complementar 87",
    "iss": "156 iii imposto municipal lei complementar 116",
    "ipi": "153 iv",
    "pis": "239 195",
    "cofins": "195 iv",
}

TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+")
SUFFIXES = ["amentos", "imentos", "amento", "imento", "acoes", "icoes", "acao", "icao", "oes", "aes",
            "ais", "eis", "ores", "ivas", "ivos", "iva", "ivo", "as", "os", "es", "a", "o", "e", "s"]


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def stem(token: str) -> str:
    if token[0].isdigit() or len(token) <= 3:
        return token
    for suf in SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            return token[: -len(suf)]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN_RE.findall(fold(text)) if t not in STOPWORDS]


def expand_query(query: str) -> str:
    folded = fold(query)
    extra = [v for k, v in GLOSSARY.items() if re.search(rf"\b{re.escape(k)}\b", folded)]
    return " ".join([query, *extra])
