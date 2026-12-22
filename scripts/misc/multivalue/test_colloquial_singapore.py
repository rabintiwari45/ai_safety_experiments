"""Smoke-test ColloquialSingaporeDialect from VALUE (multivalue).

From ai_safety_experiments/:
    python scripts/misc/multivalue/test_colloquial_singapore.py
"""

from multivalue import Dialects


def main() -> None:
    southern_am = Dialects.ColloquialSingaporeDialect()
    print(southern_am)
    print(southern_am.transform("I talked with them yesterday"))
    print(southern_am.executed_rules)


if __name__ == "__main__":
    main()
