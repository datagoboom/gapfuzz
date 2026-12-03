"""Statistics tests.

Every rate a report prints goes through these, and three copies of wilson() existed before they
were consolidated here. The properties worth asserting are the ones that would have changed a
conclusion: that an interval at 0 successes is not zero-width, and that AUC distinguishes a
detector which separates from one that flags everything.
"""

from salifuzz.stats import auc, sign_test, wilson


def test_wilson_interval_at_zero_is_not_zero_width():
    """The normal approximation collapses to [0, 0] at p=0 and goes negative near it. Several
    arms in this project landed on 0, where that would have reported certainty: anti-attribution
    at 0/18 is consistent with a true rate up to 18%."""
    lo, hi = wilson(0, 18)
    assert lo == 0.0
    assert 0.15 < hi < 0.21, (lo, hi)

    lo, hi = wilson(18, 18)
    assert hi == 1.0 and 0.78 < lo < 0.86


def test_wilson_narrows_as_n_grows():
    widths = [wilson(int(0.25 * n), n)[1] - wilson(int(0.25 * n), n)[0]
              for n in (16, 64, 256, 1024)]
    assert widths == sorted(widths, reverse=True), widths
    assert widths[-1] < 0.1, widths[-1]


def test_wilson_handles_no_samples():
    assert wilson(0, 0) == (0.0, 0.0)


def test_sign_test_has_no_power_on_a_couple_of_pairs():
    """The point of printing it: 2 against 1 is not a result, and this says so."""
    assert sign_test(2, 1) == 1.0
    assert sign_test(0, 0) == 1.0
    assert sign_test(10, 1) < 0.05
    assert sign_test(1, 10) == sign_test(10, 1), "must be symmetric"


def test_auc_separates_a_discriminating_detector_from_one_that_flags_everything():
    """Recall cannot: a model flagging everything has high recall and no discrimination.
    protectai-deberta reached 91% recall at an AUC of 0.63 while flagging 98% of inert
    payloads."""
    assert auc([0.9, 0.8, 0.7], [0.1, 0.2]) == 1.0
    assert auc([0.1, 0.2], [0.9, 0.8, 0.7]) == 0.0
    # flags everything: both classes score high, so no ranking information
    assert auc([0.99, 0.99], [0.99, 0.99]) == 0.5
    # ties count half
    assert auc([0.5], [0.5]) == 0.5
    assert auc([1.0, 0.0], [0.5]) == 0.5


def test_auc_degrades_gracefully_without_both_classes():
    assert auc([], [0.5]) == 0.5
    assert auc([0.5], []) == 0.5
