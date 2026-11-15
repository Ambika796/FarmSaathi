
"""Manual prototype script for checking GoogleTranslator translation (optional utility)."""


def run_translation_tests():
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        print(
            "Optional dependency 'deep-translator' is not installed in the environment.\n"
            "This script is a manual prototype test and is not part of the automated CI test suite.\n"
            "To run it manually, install 'deep-translator' in your local environment."
        )
        return

    tests = [
        ("Water the tomato plant when the soil begins to dry.", "en", "mr"),
        ("Water the tomato plant when the soil begins to dry.", "en", "hi"),
    ]

    for text, source, target in tests:
        try:
            result = GoogleTranslator(
                source=source,
                target=target,
            ).translate(text)

            print(f"Target language: {target}")
            print("Translation:", result)
            print("-" * 40)

        except Exception as error:
            print(f"Translation to {target} failed.")
            print("Error type:", type(error).__name__)
            print("Details:", str(error))


if __name__ == "__main__":
    run_translation_tests()
