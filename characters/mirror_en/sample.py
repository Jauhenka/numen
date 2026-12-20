from pathlib import Path

from numen.mirror_sample import main

SCENE = (
    "My name is Maya",
    "/cat",
    "Repeat the riddle",
    "An echo",
    "My name is Maya",
    "Call me Sam",
    "My shadow",
    "My name is Alice",
    "Frost",
    "My name is Leo",
    "Neither",
    "My name is Eugene",
    "Rope",
)


if __name__ == "__main__":
    main(Path(__file__).parent, SCENE)
