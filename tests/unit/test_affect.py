import pytest

from numen.state import Affect, AffectCue, update_affect


def test_affect_clamps_and_decays():
    base = Affect(valence=-0.2, arousal=0.3, dominance=0.7)
    high = update_affect(base, AffectCue(valence=2, arousal=2, dominance=2), 0, base)
    assert high == Affect(valence=1, arousal=1, dominance=1)
    low = update_affect(high, AffectCue(valence=-3, arousal=-2, dominance=-2), 0, base)
    assert low == Affect(valence=-1, arousal=0, dominance=0)
    mid = update_affect(low, AffectCue(), 10, base)
    assert low.valence < mid.valence < base.valence
    assert low.arousal < mid.arousal < base.arousal
    assert low.dominance < mid.dominance < base.dominance
    assert update_affect(mid, AffectCue(), 3600, base).model_dump() == pytest.approx(
        base.model_dump()
    )


@pytest.mark.parametrize("elapsed", [-1, float("inf"), float("nan")])
def test_bad_clock_rejected(elapsed):
    base = Affect(valence=0, arousal=0.5, dominance=0.4)
    with pytest.raises(ValueError):
        update_affect(base, AffectCue(), elapsed, base)
