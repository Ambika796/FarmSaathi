
from local_language import get_local_message

for language in ["English", "Hindi", "Kannada", "Marathi"]:
    print(f"\n{language}:")
    print(get_local_message("ask_crop", language))
    print(get_local_message("ask_soil", language))
    print(get_local_message("ask_age", language))
    print(get_local_message("general", language))
