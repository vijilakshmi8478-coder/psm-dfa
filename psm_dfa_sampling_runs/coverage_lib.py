import random, zlib
def prefix_coverage(train_strings, key):
    """Label-free coverage of a sample: share of each of 500 random probe strings (length uniform 1-12) whose longest prefix is present in the sample's prefix tree, averaged."""
    pref = {""}
    for s in train_strings:
        for i in range(1, len(s) + 1): pref.add(s[:i])
    rng = random.Random(zlib.crc32(("probe|" + key).encode())); tot = 0.0
    for _ in range(500):
        L = rng.randint(1, 12); w = "".join(rng.choice("ab") for _ in range(L)); k = 0
        while k < L and w[:k + 1] in pref: k += 1
        tot += k / L
    return tot / 500
