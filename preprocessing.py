"""Simple text cleaning shared by training and live inference."""
import re

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text):
    """Lowercase text and remove URLs, punctuation, and repeated whitespace."""
    text = str(text or "").lower()
    text = _URL_PATTERN.sub(" ", text)
    text = _PUNCTUATION_PATTERN.sub(" ", text)
    return _WHITESPACE_PATTERN.sub(" ", text).strip()
