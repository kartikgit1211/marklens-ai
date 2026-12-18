"""Unit tests for SQLAlchemy models and password security."""

from __future__ import annotations

from app.models import Trademark, User


def test_password_hashing_argon2(app):
    with app.app_context():
        user = User(email="hash@example.com", full_name="Hash Test", role="USER")
        user.set_password("StrongPass99!")
        assert user.password_hash.startswith("$argon2")
        assert user.check_password("StrongPass99!") is True
        assert user.check_password("WrongPass!") is False


def test_user_is_admin_property(app):
    with app.app_context():
        admin = User.query.filter_by(email="admin@example.com").first()
        alice = User.query.filter_by(email="alice@example.com").first()
        assert admin.is_admin is True
        assert alice.is_admin is False

        admin.is_active = False
        assert admin.is_admin is False


def test_trademark_nice_class_parsing(app):
    with app.app_context():
        tm = Trademark(
            brand_name="TestMark",
            image_path="sample_logos/sample_01.png",
            registration_number="SAMPLE-TM-777",
            owner="Test Owner",
            category="Technology",
            nice_classes=" 42, 9, invalid, 9 ",
            goods_services="Software tools",
            is_sample=True,
        )
        assert tm.nice_class_list() == [9, 42]
