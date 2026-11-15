
try:
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.util import cos_sim
except (ImportError, OSError):
    from main import SentenceTransformer, util
    cos_sim = util.cos_sim


def main():
    print("Loading FarmSaathi NLP model...")

    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    examples = {
        "irrigation": [
            "How often should I water my crops?",
            "The soil is dry and my plants need water.",
            "पिकांना किती पाणी द्यावे?",
            "मेरी फसल को पानी कब देना चाहिए?"
        ],
        "crop_health": [
            "My plant leaves are turning yellow.",
            "How can I identify crop diseases?",
            "माझ्या पिकाला रोग झाला आहे.",
            "मेरी फसल के पत्ते पीले हो रहे हैं।"
        ],
        "soil_health": [
            "How can I improve soil fertility?",
            "My soil quality is poor.",
            "मातीची सुपीकता कशी वाढवावी?",
            "मिट्टी की उर्वरता कैसे बढ़ाएँ?"
        ],
        "fertilizer": [
            "Which fertilizer should I use?",
            "My crop needs more nutrients.",
            "पिकासाठी कोणते खत वापरावे?",
            "फसल के लिए कौन सा उर्वरक सही है?"
        ]
    }

    topic_names = list(examples.keys())

    topic_descriptions = [
        description
        for topic in topic_names
        for description in examples[topic]
    ]

    topic_embeddings = model.encode(
        topic_descriptions,
        convert_to_tensor=True
    )

    print("\nModel loaded! Ask a farming question.")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("Farmer: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        question_embedding = model.encode(
            question,
            convert_to_tensor=True
        )

        similarities = cos_sim(
            question_embedding,
            topic_embeddings
        )[0]

        topic_scores = {}

        index = 0
        for topic in topic_names:
            scores = similarities[index:index + len(examples[topic])]
            topic_scores[topic] = scores.max().item()
            index += len(examples[topic])

        best_topic = max(topic_scores, key=topic_scores.get)

        print("Predicted topic:", best_topic)
        print("Similarity score:", round(topic_scores[best_topic], 3))
        print()


if __name__ == "__main__":
    main()
