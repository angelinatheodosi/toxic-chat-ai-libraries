import re
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
REPEAT_RE = re.compile(r"(.)\1{2,}")
SPACE_RE = re.compile(r"\s+")


def clean_text(text):
    """Lowercase, replace urls and emails with a token, shorten repeated letters, fix spaces."""
    text = str(text).lower()
    text = URL_RE.sub(" url ", text)
    text = EMAIL_RE.sub(" email ", text)
    text = REPEAT_RE.sub(r"\1\1", text)  # "soooo" -> "soo"
    text = SPACE_RE.sub(" ", text)
    return text.strip()