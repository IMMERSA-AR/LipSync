
#Character Creator visemes mapping for ARPABET phonemes, used in TIMIT .PHN files. See:
#  OVR viseme indices (match Unity C# CustomLipSyncMorphTarget):
#   0  sil  - silence / noise
#   1  PP   - bilabial plosive/nasal   (p, b, m)
#   2  FF   - labiodental fricative    (f, v)
#   3  TH   - dental fricative         (th, dh)
#   4  DD   - alveolar plosive         (d, t)
#   5  kk   - velar                    (k, g, ng)
#   6  CH   - palato-alveolar          (ch, sh, zh, jh)
#   7  SS   - alveolar sibilant        (s, z)
#   8  nn   - nasal / lateral          (n, l)
#   9  RR   - rhotic                   (r)
#  10  aa   - open vowel               (aa, ae, aw)
#  11  E    - mid-front vowel          (eh, ey, ay)
#  12  ih   - high-front vowel         (ih, iy)
#  13  oh   - rounded back vowel       (ao, ow, oy, ah, ax)
#  14  ou   - high rounded / labial    (uh, uw, w)

NUM_VISEMES = 15 #avaliable visemes (0-14) as per OVR Character Creator. momken yekono updated law 3refna nezawed visemes

# Keys are lowercase ARPABET labels as used in TIMIT .PHN files
PHONEME_TO_VISEME = {
    # Silence / noise
    "sil": 0,
    "sp": 0,   # short pause
    "h#": 0,   # TIMIT sentence boundary marker
    "pau": 0,
    "epi": 0,   # epenthetic silence
    "hh": 0,   # aspirate - no visible mouth movement
    "hv": 0,   # voiced h
    # 1: PP bilabials
    "p": 1,
    "b": 1,
    "m": 1,
    "em": 1,   # m
    "pcl": 1,   # before p
    "bcl": 1,   # b
    # 2: FF
    "f": 2,
    "v": 2,
    # 3: TH dentals
    "th": 3,
    "dh": 3,
    # 4: DD
    "d": 4,
    "t": 4,
    "dx": 4,   # d/t
    "q": 4,   # glottal stop (approximation)
    "dcl": 4,   # before d
    "tcl": 4,   # before t

    # 5: kk
    "k": 5,
    "g": 5,
    "ng": 5,
    "eng": 5,   # ng
    "kcl": 5,   # before k
    "gcl": 5,   # before g

    # 6: CH
    "ch": 6,
    "jh": 6,
    "sh": 6,
    "zh": 6,

    # 7: SS sibilants
    "s": 7,
    "z": 7,

    # 8: nn nasals / laterals
    "n": 8,
    "l": 8,
    "en": 8,   # syllabic n
    "el": 8,   # syllabic l
    "nx": 8,

    # 9: RR
    "r": 9,
    "er": 9,
    "axr": 9,

    # 10: aa open vowels
    "aa": 10,
    "ae": 10,
    "aw": 10,

    # 11: E mid-front vowels
    "eh": 11,
    "ey": 11,
    "ay": 11,

    # 12: ih high-front vowels + palatal glide
    "ih": 12,
    "iy": 12,
    "ix": 12,
    "y": 12,

    # 13: oh rounded back / central vowels
    "ao": 13,
    "ow": 13,
    "oy": 13,
    "ah": 13,
    "ax": 13,
    "ax-h": 13,

    # 14: ou high-rounded / labial glide
    "uh": 14,
    "uw": 14,
    "ux": 14,
    "w": 14,
}

VISEME_NAMES = [
    "sil", "PP", "FF", "TH", "DD", "kk",
    "CH", "SS", "nn", "RR", "aa", "E",
    "ih", "oh", "ou",
]
def phoneme_to_viseme(phoneme: str) -> int:
    return PHONEME_TO_VISEME.get(phoneme.lower(), 0)#default to silence if unknown phoneme

if __name__ == "__main__":
    # Quick sanity check
    tests = [("p", 1), ("f", 2), ("s", 7), ("iy", 12), ("w", 14), ("xyz", 0)]
    all_ok = True
    for ph, expected in tests:#test mapping
        got = phoneme_to_viseme(ph)
        ok = got == expected
        print(f"  {ph:4s} -> {got:2d}  {'Right' if ok else f'Wrong - expected {expected}'}")
        all_ok &= ok
    print("All OK" if all_ok else "ERRORS FOUND")
