def extract_identity_fields(entities):
    """
    Extract structured identity info from NER output.
    """
    identity = {
        "name": None,
        "location": None,
        "date_of_birth": None,
        "age": None,
        "organization": None
    }

    for ent, label in entities:
        if label == "PERSON" and not identity["name"]:
            identity["name"] = ent

        elif label in ["GPE", "LOC"] and not identity["location"]:
            identity["location"] = ent

        elif label == "DATE" and not identity["date_of_birth"]:
            identity["date_of_birth"] = ent

        elif label == "ORG" and not identity["organization"]:
            identity["organization"] = ent

        elif label == "CARDINAL" and not identity["age"]:
            identity["age"] = ent

    return identity
