"""Plan A: the development / held-out split and the hash order within a half."""
import hashlib

from phase1a.constants import ORDER_SALT, SALT


def _h(salt, qid):
    return hashlib.sha256((salt + str(qid)).encode('utf-8')).hexdigest()


def half_of(qid):
    """sha256("dkv-p1a/" + id)[0]: 0-7 development, 8-f held-out."""
    return 'dev' if _h(SALT, qid)[0] in '01234567' else 'heldout'


def hash_order(ids):
    """Ascending sha256("dkv-p1a/order/" + id)."""
    return sorted(ids, key=lambda q: _h(ORDER_SALT, q))
