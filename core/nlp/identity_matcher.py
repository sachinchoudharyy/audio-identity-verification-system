from core.nlp.semantic import SemanticMatcher

class IdentityMatcher:
    def __init__(self):
        self.matcher = SemanticMatcher()

    def match(self, extracted_identity, expected_identity):
        scores = []

        for key in expected_identity:
            if extracted_identity.get(key) and expected_identity.get(key):
                sim = self.matcher.similarity(
                    extracted_identity[key],
                    expected_identity[key]
                )
                scores.append(sim)

        if not scores:
            return 0.0

        return sum(scores) / len(scores)
