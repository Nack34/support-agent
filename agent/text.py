import unicodedata


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c if c.isalnum() or c.isspace() else " " for c in text if not unicodedata.combining(c))
