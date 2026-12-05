"""Turn a free-form question into a safe RediSearch keyword query.

User text must never be pasted into a query string as-is: characters such as `@ | ( ) - ~ * "`
are search syntax, so a question could change what the query means (or break it). We keep only
letters and digits, drop filler words, and build the query ourselves.
"""

import re

# Letters and digits only (Unicode-aware, so accents survive); everything else is a separator.
_TOKEN = re.compile(r"[^\W_]+")

# Only the fields worth matching on: article title, section and body.
_FIELDS = "@title|section|text"

# Common Spanish filler words and question words. They match almost every article, so they only
# add noise to a keyword search.
SPANISH_STOPWORDS = frozenset(
    """
    a al algo ante como con cual cuales cuando cuanto cuanta cuantos cuantas cuál cuáles cuándo
    cuánto cuánta cuántos cuántas de del donde dónde el ella ellos en entre es esta este esto
    ha hay la las le les lo los me mi mis muy no nos o para pero por porque qué que quien quién
    se si sí sin sobre su sus te tu un una uno unos unas y ya yo
    """.split()
)


def query_tokens(question: str) -> list[str]:
    """Meaningful lowercase words of a question, in order, without repeats."""
    tokens = (token for token in _TOKEN.findall(question.lower()) if token not in SPANISH_STOPWORDS)
    return list(dict.fromkeys(tokens))


def build_text_query(question: str) -> str | None:
    """A RediSearch query matching any meaningful word, or None if the question has none."""
    tokens = query_tokens(question)
    if not tokens:
        return None
    return f"{_FIELDS}:({'|'.join(tokens)})"
