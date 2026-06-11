from remidi.resrl.rewards import smooth_key_reward


def test_wrong_penalty_is_gated_by_correct():
    low = smooth_key_reward(correct=0.1, wrong=0.5)
    high = smooth_key_reward(correct=0.8, wrong=0.5)
    assert high > low


def test_reward_prefers_fewer_wrong_notes():
    clean = smooth_key_reward(correct=0.8, wrong=0.0)
    noisy = smooth_key_reward(correct=0.8, wrong=0.8)
    assert clean > noisy

