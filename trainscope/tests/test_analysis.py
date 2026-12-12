"""first_crossing_step baselines and the phase-shift vs warning split."""

from trainscope.analysis import classify_signal_crossing, first_crossing_step


def _rows(losses):
    return [{"step": i, "loss": v} for i, v in enumerate(losses)]


def test_warmup_ramp_is_not_a_crossing():
    # grad norm climbs linearly through a 30-step warmup, then sits on a noisy plateau
    ramp = [0.1 * i for i in range(30)]
    plateau = [3.0 + 0.01 * (i % 5) for i in range(100)]
    assert first_crossing_step(ramp + plateau, warmup=30) is None
    # unknown warmup: the trailing window follows the ramp instead of flagging it
    assert first_crossing_step(ramp + plateau) is None


def test_real_jump_after_warmup_is_found():
    vals = [1.0 + 0.01 * (i % 5) for i in range(120)] + [10.0] * 10
    assert first_crossing_step(vals, warmup=20) == 120
    assert first_crossing_step(vals) == 120


def test_loss_drop_without_spike_is_a_phase_shift():
    losses = [2.0] * 50 + [0.5] * 50
    assert classify_signal_crossing(_rows(losses), 50, has_spike=False) == "phase_shift"


def test_spike_in_run_keeps_the_warning():
    losses = [2.0] * 50 + [0.5] * 50
    assert classify_signal_crossing(_rows(losses), 50, has_spike=True) == "warning"


def test_rising_or_unstable_loss_is_a_warning():
    assert (
        classify_signal_crossing(_rows([2.0] * 50 + [3.0] * 50), 50, has_spike=False) == "warning"
    )
    jitter = [2.0] * 50 + [0.5 if i % 2 else 4.0 for i in range(50)]
    assert classify_signal_crossing(_rows(jitter), 50, has_spike=False) == "warning"
