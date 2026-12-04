import unittest

from flask import Flask
from werkzeug.security import generate_password_hash

from app.modules.auth import init_auth


class AuthenticationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.password_hash = generate_password_hash(
            "TestPassword123!"
        )

    def setUp(self):

        self.app = Flask(
            __name__,
            template_folder="../app/templates",
            static_folder="../app/static",
        )

        init_auth(self.app)

        self.app.config.update(
            TESTING=True,
            SECRET_KEY="test-only-secret-key",
            ADMIN_USERNAME="admin",
            ADMIN_PASSWORD_HASH=self.password_hash,
            SESSION_COOKIE_SECURE=False,
        )

        @self.app.route("/")
        def dashboard():
            return "Protected dashboard"

        @self.app.route("/upload", methods=["GET", "POST"])
        def upload():
            return "Protected upload"

        @self.app.route("/audit")
        def audit():
            return "Protected audit"

        @self.app.route("/audit.csv")
        def audit_csv():
            return "Protected CSV"

        @self.app.route("/result/<int:record_id>")
        def result(record_id):
            return "Protected result"

        @self.app.route("/result/<int:record_id>/report")
        def report(record_id):
            return "Protected report"

        @self.app.route("/image/<int:record_id>")
        def image(record_id):
            return "Protected image"

        self.client = self.app.test_client()

    def get_csrf_token(self):

        response = self.client.get("/login")

        self.assertEqual(response.status_code, 200)

        with self.client.session_transaction() as sess:
            return sess["_csrf_token"]

    def login(self, password="TestPassword123!"):

        token = self.get_csrf_token()

        return self.client.post(
            "/login",
            data={
                "username": "admin",
                "password": password,
                "_csrf_token": token,
            },
        )

    def test_login_page_is_public(self):

        response = self.client.get("/login")

        self.assertEqual(response.status_code, 200)

    def test_all_private_routes_require_login(self):

        routes = [
            "/",
            "/upload",
            "/audit",
            "/audit.csv",
            "/result/1",
            "/result/1/report",
            "/image/1",
        ]

        for route in routes:

            with self.subTest(route=route):

                response = self.client.get(route)

                self.assertEqual(response.status_code, 302)
                self.assertTrue(
                    response.location.endswith("/login")
                )

    def test_correct_password_creates_session(self):

        response = self.login()

        self.assertEqual(response.status_code, 302)

        with self.client.session_transaction() as sess:

            self.assertTrue(sess["authenticated"])
            self.assertEqual(sess["username"], "admin")

    def test_wrong_password_is_rejected(self):

        response = self.login("wrong-password")

        self.assertEqual(response.status_code, 401)

        with self.client.session_transaction() as sess:

            self.assertFalse(
                sess.get("authenticated", False)
            )

    def test_missing_csrf_token_is_rejected(self):

        response = self.client.post(
            "/login",
            data={
                "username": "admin",
                "password": "TestPassword123!",
            },
        )

        self.assertEqual(response.status_code, 400)

    def test_authenticated_user_can_access_dashboard(self):

        self.login()

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)

    def test_logout_clears_authentication(self):

        self.login()

        with self.client.session_transaction() as sess:

            sess["_csrf_token"] = "logout-test-token"

        response = self.client.post(
            "/logout",
            data={
                "_csrf_token": "logout-test-token"
            },
        )

        self.assertEqual(response.status_code, 302)

        response = self.client.get("/")

        self.assertEqual(response.status_code, 302)
        self.assertTrue(
            response.location.endswith("/login")
        )

    def test_repeated_wrong_passwords_are_limited(self):

        for _ in range(5):

            response = self.login("wrong-password")

            self.assertEqual(response.status_code, 401)

        response = self.login("wrong-password")

        self.assertEqual(response.status_code, 429)

    def test_security_headers_are_present(self):

        response = self.client.get("/login")

        self.assertEqual(
            response.headers["X-Frame-Options"],
            "DENY",
        )

        self.assertEqual(
            response.headers["X-Content-Type-Options"],
            "nosniff",
        )

        self.assertEqual(
            response.headers["Cache-Control"],
            "no-store",
        )

    def test_upload_without_csrf_is_rejected(self):

        self.login()

        response = self.client.post("/upload")

        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":

    unittest.main()