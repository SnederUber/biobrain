import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask

import web_guard


def make_app(token):
    app = Flask(__name__)

    @app.route("/")
    def index():
        return "home"

    @app.route("/health")
    def health():
        return "ok"

    @app.route("/talk", methods=["POST"])
    def talk():
        return "said"

    web_guard.install(app, token)
    return app


class ParseIntTests(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(web_guard.parse_int("42", 0, 0, 100), 42)

    def test_empty_uses_default(self):
        self.assertEqual(web_guard.parse_int("", 7, 0, 100), 7)
        self.assertEqual(web_guard.parse_int(None, 7, 0, 100), 7)

    def test_float_string(self):
        self.assertEqual(web_guard.parse_int("1e3", 0, 0, 10_000), 1000)

    def test_clamps(self):
        self.assertEqual(web_guard.parse_int("-5", 0, 0, 100), 0)
        self.assertEqual(web_guard.parse_int(10**30, 0, 0, 100), 100)

    def test_garbage_raises(self):
        for bad in ("abc", "nan", "inf", [], {}):
            with self.assertRaises(ValueError):
                web_guard.parse_int(bad, 0, 0, 100)

    def test_bool_rejected(self):
        with self.assertRaises(ValueError):
            web_guard.parse_int(True, 0, 0, 100)


class TokenTests(unittest.TestCase):
    def test_open_when_unset(self):
        self.assertTrue(web_guard.token_ok("", None))
        self.assertTrue(web_guard.token_ok("", "anything"))

    def test_match(self):
        self.assertTrue(web_guard.token_ok("s3cret", "s3cret"))

    def test_mismatch(self):
        self.assertFalse(web_guard.token_ok("s3cret", "s3cre"))
        self.assertFalse(web_guard.token_ok("s3cret", None))
        self.assertFalse(web_guard.token_ok("s3cret", ""))


class InstallTests(unittest.TestCase):
    def test_no_token_everything_open(self):
        c = make_app("").test_client()
        self.assertEqual(c.get("/").status_code, 200)
        self.assertEqual(c.post("/talk").status_code, 200)

    def test_blocks_without_key(self):
        c = make_app("k1").test_client()
        self.assertEqual(c.get("/").status_code, 401)
        self.assertEqual(c.post("/talk").status_code, 401)

    def test_health_stays_open(self):
        c = make_app("k1").test_client()
        self.assertEqual(c.get("/health").status_code, 200)

    def test_header_key(self):
        c = make_app("k1").test_client()
        self.assertEqual(c.post("/talk", headers={"X-Bio-Key": "k1"}).status_code, 200)
        self.assertEqual(c.post("/talk", headers={"X-Bio-Key": "nope"}).status_code, 401)

    def test_query_key_sets_cookie_then_cookie_works(self):
        c = make_app("k1").test_client()
        r = c.get("/?key=k1")
        self.assertEqual(r.status_code, 200)
        cookie = r.headers.get("Set-Cookie", "")
        self.assertIn("bio_key=k1", cookie)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        self.assertEqual(c.post("/talk").status_code, 200)

    def test_wrong_query_key(self):
        c = make_app("k1").test_client()
        self.assertEqual(c.get("/?key=k2").status_code, 401)


if __name__ == "__main__":
    unittest.main()
