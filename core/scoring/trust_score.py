def compute_trust_score(semantic, stress, ner_score, hesitation):
    stress_conf = 1 - stress
    hesitation_conf = 1 - hesitation

    trust = (
        0.35 * semantic +
        0.25 * stress_conf +
        0.20 * ner_score +
        0.20 * hesitation_conf
    )

    return round(trust * 100, 2)
