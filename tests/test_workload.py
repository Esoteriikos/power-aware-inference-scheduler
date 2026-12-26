import pytest

from powersched.steps import Steps
from powersched.workload import Workload, generate


def test_same_seed_same_requests():
    w = Workload(rate=5, duration_s=20)
    assert generate(w) == generate(w)
    assert generate(w) != generate(Workload(rate=5, duration_s=20, seed=2))


def test_rate_and_lengths_match_the_request():
    reqs = generate(Workload(rate=20, duration_s=200, prompt_tokens=100, output_tokens=50))
    assert len(reqs) / 200 == pytest.approx(20, rel=0.1)
    assert sum(len(r.prompt) for r in reqs) / len(reqs) == pytest.approx(100, rel=0.05)
    assert sum(r.output_tokens for r in reqs) / len(reqs) == pytest.approx(50, rel=0.05)
    assert min(r.output_tokens for r in reqs) >= 1
    assert [r.arrival_s for r in reqs] == sorted(r.arrival_s for r in reqs)


def test_refuses_requests_the_server_cannot_hold():
    with pytest.raises(ValueError, match="--max-model-len"):
        generate(Workload(prompt_tokens=4000, output_tokens=1000, max_total_tokens=2048))


def test_rate_follows_its_steps():
    rate = Steps.parse("5/50@100/5@200")
    times = [r.arrival_s for r in generate(Workload(rate=rate, duration_s=300, prompt_tokens=4))]
    counts = [sum(a <= t < a + 100 for t in times) for a in (0, 100, 200)]
    assert counts[0] / 100 == pytest.approx(5, rel=0.25)
    assert counts[1] / 100 == pytest.approx(50, rel=0.1)
    assert counts[2] / 100 == pytest.approx(5, rel=0.25)


def test_steps_parse_and_print():
    s = Steps.parse("4/8@40/4@80")
    assert [s.at(t) for t in (0, 39.9, 40, 100)] == [4, 4, 8, 4]
    assert [s.next_change(t) for t in (0, 40, 80)] == [40, 80, None]
    assert str(s) == "4/8@40/4@80"
    assert Steps.parse("4") == Steps.of(4)


@pytest.mark.parametrize("text", ["4@5", "4/8", "4/8@40/4@30", "4/0@10", "x"])
def test_bad_steps_are_refused(text):
    with pytest.raises(ValueError):
        Steps.parse(text)
