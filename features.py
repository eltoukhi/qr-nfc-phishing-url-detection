import re, math
from urllib.parse import urlsplit
import numpy as np
from collections import Counter

SHAPE = re.compile(r'^https://www\.[^/]+/?$')

def shape_rule(u):
    return 1 if SHAPE.match(str(u).strip()) else 0

def entropy(s):
    if not s: return 0.0
    c=Counter(s); n=len(s)
    return -sum((v/n)*math.log2(v/n) for v in c.values())

def feats(u):
    u=str(u).strip()
    try:
        sp=urlsplit(u)
        host=sp.netloc.lower(); path=sp.path or ''; query=sp.query or ''
    except Exception:
        host=''; path=''; query=''
    host_np = host.split(':')[0]
    is_ip = 1 if re.match(r'^\d{1,3}(\.\d{1,3}){3}$', host_np) else 0
    n=len(u) or 1
    digits=sum(ch.isdigit() for ch in u)
    letters=sum(ch.isalpha() for ch in u)
    return [
        len(u), digits, letters,
        u.count('.'), u.count('-'), u.count('/'), u.count('_'), u.count('%'),
        u.count('@'), u.count('?'), u.count('='), u.count('&'), u.count('#'), u.count('~'),
        is_ip, len(host_np), len(path), max(0, host_np.count('.')-1),
        1 if u.startswith('https://') else 0,
        1 if host_np.startswith('www.') else 0,
        digits/n, (u.count('.')+u.count('-')+u.count('_')+u.count('%')+u.count('@')+u.count('?'))/n,
        len(query.split('&')) if query else 0,
        len(host_np.split('.')[-1]) if '.' in host_np else 0,
        max((len(t) for t in re.split(r'[./?&=_-]', u) if t), default=0),
        entropy(u),
    ]

NAMES=['len','digits','letters','dots','hyphens','slashes','underscore','percent','at','question',
       'equals','amp','hash','tilde','is_ip','host_len','path_len','subdomains','https','www',
       'digit_ratio','special_ratio','n_params','tld_len','longest_token','entropy']
