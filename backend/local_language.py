
"""Basic local language fallback for FarmSaathi."""

MESSAGES = {
    "English": {
        "ask_crop": "Which crop are you growing?",
        "ask_soil": "What type of soil do you have?",
        "ask_age": "How old is your crop?",
        "general": (
            "I can help with irrigation, crop health, "
            "soil health, and fertilizers."
        ),
        "fallback": (
            "Please share your crop name and describe "
            "your farming question."
        ),
        "crop_saved": "I've noted your crop is {crop}.",
        "soil_saved": "I've noted your soil type as {soil}.",
        "age_saved": "I've noted your crop age as {age}.",
        "soil_prompt": "What type of soil do you have?",
        "age_prompt": "How old are your plants?",
        "saved_details": (
            "I've saved your farming details:\nCrop: {crop}\n"
            "Soil: {soil}\nCrop age: {age}\nPest: {pest}\n"
            "Symptoms: {symptoms}\nIrrigation need: {irrigation}\n"
            "Fertilizer: {fertilizer}"
        ),
        "context_details": "\n\nCrop: {crop}\nSoil: {soil}\nCrop age: {age}",
        "remembered_crop": "Remembered crop: {crop}.",
    },
    "Hindi": {
        "ask_crop": "आप कौन सी फसल उगा रहे हैं?",
        "ask_soil": "आपकी मिट्टी किस प्रकार की है?",
        "ask_age": "आपकी फसल कितने दिन पुरानी है?",
        "general": (
            "मैं सिंचाई, फसल स्वास्थ्य, मिट्टी और "
            "खाद से जुड़े सवालों में मदद कर सकता हूँ।"
        ),
        "fallback": (
            "कृपया अपनी फसल का नाम और खेती से जुड़ा "
            "अपना सवाल बताएं।"
        ),
        "crop_saved": "मैंने आपकी फसल {crop} नोट कर ली है।",
        "soil_saved": "मैंने आपकी मिट्टी {soil} नोट कर ली है।",
        "age_saved": "मैंने फसल की उम्र {age} नोट कर ली है।",
        "soil_prompt": "आपकी मिट्टी किस प्रकार की है?",
        "age_prompt": "आपकी फसल कितने दिन पुरानी है?",
        "saved_details": (
            "आपकी खेती की जानकारी:\nफसल: {crop}\nमिट्टी: {soil}\n"
            "फसल की उम्र: {age}\nकीट: {pest}\nलक्षण: {symptoms}\n"
            "सिंचाई की जरूरत: {irrigation}\nउर्वरक: {fertilizer}"
        ),
        "context_details": "\n\nफसल: {crop}\nमिट्टी: {soil}\nफसल की उम्र: {age}",
        "remembered_crop": "याद रखी गई फसल: {crop}।",
    },
    "Marathi": {
        "ask_crop": "तुम्ही कोणते पीक घेत आहात?",
        "ask_soil": "तुमची माती कोणत्या प्रकारची आहे?",
        "ask_age": "तुमचे पीक किती दिवसांचे आहे?",
        "general": (
            "मी सिंचन, पीक आरोग्य, माती आणि "
            "खतांबद्दल मदत करू शकतो."
        ),
        "fallback": (
            "कृपया तुमच्या पिकाचे नाव आणि शेतीशी "
            "संबंधित प्रश्न सांगा."
        ),
        "crop_saved": "तुमचे पीक {crop} आहे, हे नोंदवले आहे.",
        "soil_saved": "तुमची {soil} माती नोंदवली आहे.",
        "age_saved": "तुमच्या पिकाचे वय {age} नोंदवले आहे.",
        "soil_prompt": "तुमची माती कोणत्या प्रकारची आहे?",
        "age_prompt": "तुमचे पीक किती दिवसांचे आहे?",
        "saved_details": (
            "तुमची शेतीविषयक माहिती:\nपीक: {crop}\nमाती: {soil}\n"
            "पिकाचे वय: {age}\nकीड: {pest}\nलक्षणे: {symptoms}\n"
            "सिंचनाची गरज: {irrigation}\nखत: {fertilizer}"
        ),
        "context_details": "\n\nपीक: {crop}\nमाती: {soil}\nपिकाचे वय: {age}",
        "remembered_crop": "नोंदवलेले पीक: {crop}.",
    },
    "Kannada": {
        "ask_crop": "ನೀವು ಯಾವ ಬೆಳೆ ಬೆಳೆಯುತ್ತಿದ್ದೀರಿ?",
        "ask_soil": "ನಿಮ್ಮ ಮಣ್ಣಿನ ವಿಧ ಯಾವುದು?",
        "ask_age": "ನಿಮ್ಮ ಬೆಳೆ ಎಷ್ಟು ದಿನಗಳದು?",
        "general": (
            "ನೀರಾವರಿ, ಬೆಳೆ ಆರೋಗ್ಯ, ಮಣ್ಣಿನ ಆರೋಗ್ಯ ಮತ್ತು "
            "ಗೊಬ್ಬರದ ಬಗ್ಗೆ ಸಹಾಯ ಮಾಡಬಹುದು."
        ),
        "fallback": (
            "ದಯವಿಟ್ಟು ನಿಮ್ಮ ಬೆಳೆಯ ಹೆಸರು ಮತ್ತು ಕೃಷಿ ಪ್ರಶ್ನೆಯನ್ನು ತಿಳಿಸಿ."
        ),
        "crop_saved": "ನಿಮ್ಮ ಬೆಳೆ {crop} ಎಂದು ದಾಖಲಿಸಿದ್ದೇನೆ.",
        "soil_saved": "ನಿಮ್ಮ {soil} ಮಣ್ಣಿನ ವಿಧವನ್ನು ದಾಖಲಿಸಿದ್ದೇನೆ.",
        "age_saved": "ನಿಮ್ಮ ಬೆಳೆಯ ವಯಸ್ಸು {age} ಎಂದು ದಾಖಲಿಸಿದ್ದೇನೆ.",
        "soil_prompt": "ನಿಮ್ಮ ಮಣ್ಣಿನ ವಿಧ ಯಾವುದು?",
        "age_prompt": "ನಿಮ್ಮ ಬೆಳೆ ಎಷ್ಟು ದಿನಗಳದು?",
        "saved_details": (
            "ನಿಮ್ಮ ಕೃಷಿ ವಿವರಗಳು:\nಬೆಳೆ: {crop}\nಮಣ್ಣು: {soil}\n"
            "ಬೆಳೆಯ ವಯಸ್ಸು: {age}\nಕೀಟ: {pest}\nಲಕ್ಷಣಗಳು: {symptoms}\n"
            "ನೀರಾವರಿ ಅಗತ್ಯ: {irrigation}\nಗೊಬ್ಬರ: {fertilizer}"
        ),
        "context_details": "\n\nಬೆಳೆ: {crop}\nಮಣ್ಣು: {soil}\nಬೆಳೆಯ ವಯಸ್ಸು: {age}",
        "remembered_crop": "ನೆನಪಿನಲ್ಲಿರುವ ಬೆಳೆ: {crop}.",
    },
}


def get_local_message(key, language="English"):
    """Return a predefined message for the selected language."""
    language = language.strip().title()

    if language not in MESSAGES:
        language = "English"

    return MESSAGES[language].get(
        key,
        MESSAGES["English"]["fallback"],
    )
