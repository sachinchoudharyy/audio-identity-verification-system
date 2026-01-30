import spacy

class NEREngine:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_trf")

    def extract_entities(self, text):
        doc = self.nlp(text)
        return [(ent.text, ent.label_) for ent in doc.ents]
