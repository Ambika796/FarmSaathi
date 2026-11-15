from agricultural_nlp import detect_language


samples = [
    ("How often should I water my tomato plants?", "English", "English"),
    ("मुझे टमाटर के पौधों को कितनी बार पानी देना चाहिए?", "Hindi", "Hindi"),
    ("माझ्या टोमॅटोच्या झाडांना किती वेळा पाणी द्यावे?", "Marathi", "Marathi"),
    ("ಟೊಮೇಟೊ ಗಿಡಗಳಿಗೆ ಎಷ್ಟು ಬಾರಿ ನೀರು ಹಾಕಬೇಕು?", "Kannada", "Kannada"),
]

for text, selected_language, expected_language in samples:
    language = detect_language(text, selected_language)
    print("Text:", text)
    print("Detected language:", language)
    if language != expected_language:
        raise AssertionError(
            f"Expected {expected_language}, but detected {language}"
        )
    print("-" * 40)
