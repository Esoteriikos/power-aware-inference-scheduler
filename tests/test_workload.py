import pytest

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
