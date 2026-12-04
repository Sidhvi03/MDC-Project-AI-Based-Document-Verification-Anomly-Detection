
"""One-time local admin credential configuration."""

from pathlib import Path
from getpass import getpass
import secrets

from dotenv import set_key, dotenv_values
from werkzeug.security import generate_password_hash


BASE_DIR = Path(__file__).resolve().parents[1]
ENV_PATH = BASE_DIR / ".env"


def main():

    print("=" * 55)
    print("SECURE ADMIN CONFIGURATION")
    print("=" * 55)

    existing = (
        dotenv_values(ENV_PATH)
        if ENV_PATH.exists()
        else {}
    )

    if existing.get("ADMIN_PASSWORD_HASH"):
        print("\nAdmin credentials already exist.")

        confirm = input(
            "Do you want to update them? (y/N): "
        ).strip().lower()

        if confirm != "y":
            print("Existing credentials preserved.")
            return

    username = input(
        "\nEnter your existing username: "
    ).strip()

    if not username:
        print("Username cannot be empty.")
        return

    password = getpass(
        "Enter your existing password: "
    )

    confirm_password = getpass(
        "Confirm password: "
    )

    if password != confirm_password:
        print("Passwords do not match.")
        return

    if len(password) < 8:
        print("Password must contain at least 8 characters.")
        return

    if len(password) > 1024:
        print("Password is too long.")
        return

    password_hash = generate_password_hash(password)

    secret_key = (
        existing.get("FLASK_SECRET_KEY")
        or secrets.token_hex(32)
    )

    ENV_PATH.touch(exist_ok=True)

    set_key(
        str(ENV_PATH),
        "ADMIN_USERNAME",
        username,
    )

    set_key(
        str(ENV_PATH),
        "ADMIN_PASSWORD_HASH",
        password_hash,
    )

    set_key(
        str(ENV_PATH),
        "FLASK_SECRET_KEY",
        secret_key,
    )

    set_key(
        str(ENV_PATH),
        "COOKIE_SECURE",
        "0",
    )

    print("\n" + "=" * 55)
    print("ADMIN CONFIGURATION SAVED SUCCESSFULLY")
    print("=" * 55)

    print("Username:", username)
    print("Password: securely hashed")
    print("Flask secret key: configured")
    print("Configuration file:", ENV_PATH)

    print("\nYou can now start the application using:")
    print("python -m app.main")

    print("\nDo not upload your .env file to GitHub.")


if __name__ == "__main__":
    main()
