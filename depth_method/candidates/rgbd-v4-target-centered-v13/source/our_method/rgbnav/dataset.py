SPLITS = {"train":"train", "val":"validation_same_layout", "test":"test_same_layout",
          "validation_same_layout":"validation_same_layout", "test_same_layout":"test_same_layout"}


def canonical_split(value):
    if value not in SPLITS:
        raise ValueError("Unknown dataset split")
    return SPLITS[value]
