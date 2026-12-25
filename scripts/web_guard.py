import hmac
import math

from flask import jsonify, request

OPEN_PATHS = ("/health",)
COOKIE = "bio_key"


def parse_int(value, default, lo, hi):
    if value is None or value == "":
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("not a number")
    if isinstance(value, int):
        n = value
    else:
        f = float(value)
        if not math.isfinite(f):
            raise ValueError("not finite")
        n = int(f)
    return max(lo, min(hi, n))


def token_ok(expected, supplied):
    if not expected:
        return True
    if not supplied:
        return False
    return hmac.compare_digest(str(expected).encode(), str(supplied).encode())


def install(app, token):
    if not token:
        return

    @app.before_request
    def _gate():
        if request.path in OPEN_PATHS:
            return None
        supplied = request.args.get("key") or request.headers.get("X-Bio-Key") or request.cookies.get(COOKIE)
        if token_ok(token, supplied):
            return None
        return jsonify({"error": "access key required"}), 401

    @app.after_request
    def _remember(resp):
        q = request.args.get("key")
        if q and token_ok(token, q):
            resp.set_cookie(COOKIE, q, httponly=True, samesite="Strict", secure=request.is_secure, max_age=30 * 86400)
        return resp
