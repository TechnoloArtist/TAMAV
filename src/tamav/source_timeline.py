"""Shared lexical formatting, independent of the ASR provider."""

import re


def join_words(words, language):
    pieces = [str(w.get('text', '')).strip() for w in words]
    if language in {'cmn', 'zho', 'zh'}:
        return ''.join(pieces).strip()
    return re.sub(r'\s+([,.;:!?])', r'\1', ' '.join(pieces)).strip()
