import pytest

from numen.policy import Audience, Policy


def test_unknown_audience_public_only():
    for audience in (Audience(), Audience(unknown_present=False)):
        assert Policy.allowed_visibility(audience, "public")
        for label in ("faction:order", "private:a", "gm_only", "gm", "", "PUBLIC"):
            assert not Policy.allowed_visibility(audience, label)


@pytest.mark.parametrize(
    "roles,allowed",
    [
        ({"a": ("order",), "b": ("order", "crew")}, True),
        ({"a": ("order",), "b": ("crew",)}, False),
        ({"a": ("order",)}, False),
    ],
)
def test_all_known_listeners_must_have_permission(roles, allowed):
    group = Audience(
        known_ids=("a", "b"), verified_roles=roles, unknown_present=False, speaker_id="a"
    )
    assert Policy.allowed_visibility(group, "faction:order") is allowed
    for label in ("private:a", "private:b", "faction:", "gm_only", "public "):
        assert not Policy.allowed_visibility(group, label)


def test_ambiguous_speaker_cannot_retrieve_private_memory():
    group = Audience(known_ids=("a",), unknown_present=False)
    assert not Policy.allowed_visibility(group, "private:a")
    with pytest.raises(ValueError):
        Audience(known_ids=("a",), speaker_id="b", unknown_present=False)
