from datetime import UTC, datetime, timedelta

import pytest

from numen.identity import ConsentRecord, Embedding, IdentityStore
from numen.memory import MemoryRepository

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def consent(player="a", **changes):
    fields = {
        "session_id": "game",
        "player_id": player,
        "granted": True,
        "granted_at": NOW,
        "expires_at": NOW + timedelta(hours=1),
    }
    return ConsentRecord(**(fields | changes))


def sample(t=0, xy=(1.0, 0.0), track="solo"):
    return Embedding(track_id=track, at_s=t, values=xy)


@pytest.fixture
def store(tmp_path):
    with MemoryRepository(tmp_path / "play.sqlite", clock=lambda: NOW) as repo:
        yield IdentityStore(repo)


@pytest.mark.parametrize(
    "changes",
    [
        {"player_id": "b"},
        {"granted": False},
        {"session_id": "foreign"},
        {"expires_at": NOW},
        {"granted_at": NOW + timedelta(minutes=1)},
    ],
)
def test_enrollment_requires_valid_consent(store, changes):
    with pytest.raises(ValueError):
        store.enroll("game", "a", consent(**changes), [sample()])
    assert not store.has_consent("game", "a")


def test_ambiguous_match_returns_unknown(store):
    store.enroll("game", "a", consent(), [sample()])
    store.enroll("game", "b", consent("b"), [sample(xy=(1.0, 0.1))])
    for t in range(5):
        result = store.recognize("game", sample(t))
        assert result.status == "ambiguous" and result.player_id is None


def test_cross_session_match_forbidden(store):
    store.enroll("game", "a", consent(), [sample()])
    for i in range(4):
        assert store.recognize("other", sample(i)).player_id is None
    assert store.recognize("game", sample(4)).player_id is None
    assert store.recognize("game", sample(5)).player_id == "a"


def test_temporal_gate_requires_fresh_consecutive_same_track(store):
    store.enroll("game", "a", consent(), [sample()])
    for frame in [
        sample(),
        sample(),
        sample(1, track="guest"),
        sample(2, (0.0, 1.0)),
        sample(3),
        sample(10),
    ]:
        assert store.recognize("game", frame).player_id is None
    assert store.recognize("game", sample(11)).player_id == "a"


def test_expiry_purges_templates_on_reopen(tmp_path):
    path = tmp_path / "game.sqlite"
    with MemoryRepository(path, clock=lambda: NOW) as repo:
        ids = IdentityStore(repo)
        ids.enroll("game", "a", consent(), [sample()])
        assert ids.path.stat().st_mode & 0o777 == 0o600
    with MemoryRepository(path, clock=lambda: NOW + timedelta(hours=1)) as repo:
        ids = IdentityStore(repo)
        assert not ids.has_consent("game", "a")
    with MemoryRepository(path, clock=lambda: NOW) as repo:
        assert not IdentityStore(repo).has_consent("game", "a")


def test_reset_and_end_forget_only_scoped_enrollment(store):
    for session in ("game", "two", "three"):
        store.enroll(session, "a", consent(session_id=session), [sample()])
    store.end_session("game")
    store.repository.reset("two")
    assert not store.has_consent("game", "a")
    assert not store.has_consent("two", "a")
    assert store.has_consent("three", "a")


@pytest.mark.parametrize(
    "values", [(float("nan"), 0.123456789), (0.0, 0.0), (), (1.0, float("inf"))]
)
def test_invalid_template_has_no_diagnostic_data(values):
    with pytest.raises(ValueError) as error:
        sample(xy=values)
    assert "123456789" not in str(error.value)
    assert "123456789" not in repr(sample(xy=(0.123456789, 1.0)))


def test_reopened_store_forgets_streak_after_revocation(tmp_path):
    path = tmp_path / "db.sqlite"
    with MemoryRepository(path, clock=lambda: NOW) as repo:
        ids = IdentityStore(repo)
        ids.enroll("game", "a", consent(), [sample()])
        assert ids.recognize("game", sample()).player_id is None
        with MemoryRepository(path, clock=lambda: NOW) as other:
            assert IdentityStore(other).has_consent("game", "a")
            other.delete_subject("game", "a")
        assert not ids.has_consent("game", "a")
        ids.enroll("game", "a", consent(), [sample()])
        assert ids.recognize("game", sample(1)).player_id is None


def test_refuse_exposed_or_linked_file(tmp_path):
    with MemoryRepository(tmp_path / "g.sqlite", clock=lambda: NOW) as repo:
        path = IdentityStore(repo).path
    path.chmod(0o644)
    with (
        MemoryRepository(tmp_path / "g.sqlite", clock=lambda: NOW) as repo,
        pytest.raises(PermissionError),
    ):
        IdentityStore(repo)
    moved = path.rename(tmp_path / "elsewhere")
    moved.chmod(0o600)
    path.symlink_to(moved)
    with (
        MemoryRepository(tmp_path / "g.sqlite", clock=lambda: NOW) as repo,
        pytest.raises(PermissionError),
    ):
        IdentityStore(repo)


def test_gate_needs_stable_suitable_face_and_throttles():
    from numen.providers.vision import Face, SampleGate

    face = Face(x=0.2, y=0.0, confidence=0.99)
    gate = SampleGate()
    assert not gate.ready([face], 0)
    assert not gate.ready([face], 0.1)
    assert gate.ready([face], 0.2)
    assert not gate.ready([face], 0.3)
    assert gate.ready([face], 0.8)
    with pytest.raises(ValueError):
        gate.ready([face, face], 0.9)
    for t in range(3):
        assert not SampleGate().ready([face.model_copy(update={"confidence": 0.5})], t)


@pytest.mark.parametrize("change", ["lost", "moved", "weak"])
def test_broken_continuity_aborts_checkin(change):
    from numen.providers.vision import Face, SampleGate

    gate = SampleGate()
    face = Face(x=0.1, y=0.2, confidence=0.99)
    for i in range(3):
        gate.ready([face], i * 0.1)
    with pytest.raises(ValueError):
        gate.ready(
            {
                "lost": [],
                "moved": [face.model_copy(update={"x": -0.6})],
                "weak": [face.model_copy(update={"confidence": 0.5})],
            }[change],
            1,
        )


def test_corrupt_model_rejected_before_import(tmp_path):
    from numen.providers.vision import OpenCV

    (tmp_path / "face_detection_yunet_2023mar.onnx").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        OpenCV(tmp_path)


def test_template_permissions_checked_again_before_writes(store):
    store.path.chmod(0o644)
    with pytest.raises(PermissionError):
        store.enroll("game", "a", consent(), [sample()])


def test_out_of_order_observation_cannot_supply_a_vote(store):
    store.enroll("game", "a", consent(), [sample()])
    assert store.recognize("game", sample(5)).player_id is None
    assert store.recognize("game", sample(1)).player_id is None
    assert store.recognize("game", sample(2)).player_id is None


@pytest.mark.parametrize(
    "count,confidence,width",
    [(0, 1, 100), (2, 1, 100), (1, 0.85, 100), (1, 0.95, 70), (1, 0.95, 310)],
)
def test_photo_requires_single_suitable_face(count, confidence, width):
    from types import SimpleNamespace

    from numen.providers.vision import Face, photo_sample

    model = SimpleNamespace(
        detect=lambda _: [(Face(x=0, y=0, confidence=confidence), (20, 20, width, 120))] * count
    )
    image = SimpleNamespace(shape=(320, 320, 3))
    with pytest.raises(ValueError):
        photo_sample(model, image)
    model.detect = lambda _: [(Face(x=0, y=0, confidence=0.95), (20, 20, 100, 120))]
    model.embed = lambda *_: (1.0, 0.0)
    assert photo_sample(model, image).values == (1.0, 0.0)


def test_form_parses_optional_fields():
    from numen.cast_editor import read_form

    data = {
        "name": "Луна",
        "relation": "love",
        "greeting": "",
        "background": "Маг",
        "question": "",
        "answers": "",
        "reward": "",
    }
    assert read_form(data).quest is None
    with pytest.raises(ValueError):
        read_form(data | {"question": "Кто?"})
    card = read_form(data | {"question": "Кто?", "answers": "а | б", "reward": "Приз"})
    assert card.quest.answers == ("а", "б")


def test_direct_enrollment_cannot_extend_beyond_a_year(store):
    with pytest.raises(ValueError):
        store.enroll(
            "game", "a", consent(expires_at=NOW + timedelta(days=365, seconds=1)), [sample()]
        )
    assert not store.has_consent("game", "a")
