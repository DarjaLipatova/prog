"""Normalize English film reviews for the classifier."""

import html
import re


def clean(text):
    text = re.sub(r"<[^>]*>", " ", html.unescape(text)).lower()
    text = re.sub(r"n['’]t\b", " not", text)
    return " ".join(text.split())
