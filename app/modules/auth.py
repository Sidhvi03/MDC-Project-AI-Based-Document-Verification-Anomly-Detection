import os
import secrets
import hmac
import time

from datetime import timedelta
from threading import Lock

from flask import (
    abort,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from werkzeug.security import check_password_hash


def init_auth(app):

    app.config.update(
        SECRET_KEY=os.getenv("FLASK_SECRET_KEY")
        or secrets.token_hex(32),

        ADMIN_USERNAME=os.getenv(
            "ADMIN_USERNAME", "admin"
        ),

        ADMIN_PASSWORD_HASH=os.getenv(
            "ADMIN_PASSWORD_HASH", ""
        ),

        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",

        SESSION_COOKIE_SECURE=(
            os.getenv("COOKIE_SECURE", "0") == "1"
        ),

        PERMANENT_SESSION_LIFETIME=timedelta(hours=2),

        LOGIN_MAX_ATTEMPTS=5,
        LOGIN_LOCK_SECONDS=300,
    )

    login_attempts = {}
    attempts_lock = Lock()

    def csrf_token():

        if "_csrf_token" not in session:
            session["_csrf_token"] = secrets.token_hex(32)

        return session["_csrf_token"]

    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.before_request
    def protect_routes():

        if request.endpoint == "static":
            return None

        if request.endpoint != "login":
            if not session.get("authenticated"):
                return redirect(url_for("login"))

        if request.method in ("POST", "PUT", "PATCH", "DELETE"):

            expected = session.get("_csrf_token", "")
            supplied = request.form.get("_csrf_token", "")

            if not expected or not hmac.compare_digest(
                expected.encode("utf-8"),
                supplied.encode("utf-8"),
            ):
                abort(400, description="Invalid CSRF token.")

        return None

    @app.route("/login", methods=["GET", "POST"])
    def login():

        if session.get("authenticated"):
            return redirect(url_for("dashboard"))

        if request.method == "POST":

            username = request.form.get("username", "")
            password = request.form.get("password", "")

            password_hash = app.config["ADMIN_PASSWORD_HASH"]

            if not password_hash:
                flash("Admin credentials are not configured.")
                return render_template("login.html"), 503

            client_ip = request.remote_addr or "unknown"
            now = time.monotonic()

            with attempts_lock:

                window = app.config["LOGIN_LOCK_SECONDS"]
                max_attempts = app.config["LOGIN_MAX_ATTEMPTS"]

                expired = [
                    key for key, value in login_attempts.items()
                    if now - value["started"] >= window
                ]

                for key in expired:
                    login_attempts.pop(key, None)

                record = login_attempts.setdefault(
                    client_ip,
                    {"count": 0, "started": now},
                )

                if record["count"] >= max_attempts:

                    flash(
                        "Too many login attempts. "
                        "Please try again later."
                    )

                    return render_template("login.html"), 429

                record["count"] += 1

            valid_user = hmac.compare_digest(
                username.encode("utf-8"),
                app.config["ADMIN_USERNAME"].encode("utf-8"),
            )

            valid_password = (
                len(password) <= 1024
                and check_password_hash(
                    password_hash, password
                )
            )

            if valid_user and valid_password:

                with attempts_lock:
                    login_attempts.pop(client_ip, None)

                session.clear()
                session["authenticated"] = True
                session["username"] = username
                session.permanent = True

                return redirect(url_for("dashboard"))

            flash("Invalid username or password.")

            return render_template("login.html"), 401

        return render_template("login.html")

    @app.post("/logout")
    def logout():

        session.clear()

        flash("You have been logged out.")

        return redirect(url_for("login"))

    @app.after_request
    def security_headers(response):

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"

        if request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"

        return response