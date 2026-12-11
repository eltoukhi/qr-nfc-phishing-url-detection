"""24 URL-string features reconstructed from the paper's description (Section 4.1):
"lengths, character counts, host and path structure, HTTPS, IPv4 host and www prefix".
The manuscript does not list the 24 features (Appendix reads "None"), so this set is a
reconstruction, not the authors' code. Everything is computed from the URL string alone.
"""
import re
from urllib.parse import urlsplit

IP_RE = re.compile(r'^\d{1,3}(\.\d{1,3}){3}$')
SPECIAL = set('.-_%=?&@#~+$!,;:()[]{}|\\^"\'<>*`')

NAMES = [
    'url_len', 'host_len', 'path_len', 'query_len',
    'n_letters', 'n_digits', 'n_dots', 'n_hyphens', 'n_underscores', 'n_slashes',
    'n_at', 'n_percent', 'n_equals', 'n_qmark', 'n_amp', 'n_hash',
    'letter_ratio', 'digit_ratio', 'special_ratio',
    'is_ip', 'n_subdomains', 'tld_len', 'is_https', 'has_www',
]
assert len(NAMES) == 24


def feats24(u):
    u = str(u).strip()
    try:
        sp = urlsplit(u)
        host = sp.netloc.lower()
        path = sp.path or ''
        query = sp.query or ''
    except Exception:
        host, path, query = '', '', ''
    host_np = host.split(':')[0]
    n = len(u) or 1
    digits = sum(c.isdigit() for c in u)
    letters = sum(c.isalpha() for c in u)
    special = sum(c in SPECIAL for c in u)
    labels = host_np.split('.') if host_np else []
    tld = labels[-1] if len(labels) > 1 else ''
    return [
        len(u), len(host_np), len(path), len(query),
        letters, digits, u.count('.'), u.count('-'), u.count('_'), u.count('/'),
        u.count('@'), u.count('%'), u.count('='), u.count('?'), u.count('&'), u.count('#'),
        letters / n, digits / n, special / n,
        1 if IP_RE.match(host_np) else 0,
        max(0, len(labels) - 2),
        len(tld),
        1 if u.startswith('https://') else 0,
        1 if host_np.startswith('www.') else 0,
    ]
