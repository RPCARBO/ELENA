import random
import joblib
from .preprocess import preprocess_text

model = joblib.load('models/emotion_classifier.joblib')

response_templates = {
    'joy': [
        "The joy in your words is uplifting! Could you share what's creating this happiness?",
        "It's wonderful to sense this joy. What makes this experience meaningful for you?",
        "Your positive energy shines through. Would you like to explore the source of this joy?"
    ],
    'sadness': [
        "I hear the sadness in your words. Would you feel comfortable sharing more about this?",
        "This sadness sounds important. I'm here to listen if you want to explore it further.",
        "Thank you for sharing this heavy feeling. What would you like me to understand about your sadness?"
    ],
    'anger': [
        "I sense frustration here. Could you help me understand what's behind this anger?",
        "Anger can be a powerful emotion. Would you like to explore what's triggering this response?",
        "Let's try to understand this together. What situation is bringing up these feelings of anger?"
    ],
    'fear': [
        "Fear can feel overwhelming. Would you like to share more about what you're experiencing?",
        "Let's explore this anxiety together. What aspects feel most concerning right now?",
        "I sense some apprehension. What would help you feel safer while discussing this?"
    ],
    'love': [
        "Love is such a powerful emotion. Would you like to expand on what you're experiencing?",
        "This feeling of connection sounds meaningful. What makes it special for you?",
        "Could you tell me more about the relationships inspiring these feelings of love?"
    ],
    'surprise': [
        "Surprise can be complex. Would you like to explore what makes this unexpected?",
        "This surprise sounds significant. What would you like me to understand about it?",
        "Let's unpack this together. What aspects of the surprise feel most impactful?"
    ]
}

def chat_interface(model):
    print("\nElena: Hello! I'm Elena, your emotional health companion.")
    name = input("Elena: Before we begin, how would you like me to address you? ")
    print(f"\nElena: Thank you, {name}. Let's create a safe space for our conversation.")
    print("Elena: You can type 'quit' at any time to end our session.\n")

    while True:
        user_input = input(f"{name}: ")

        if user_input.lower() == 'quit':
            print("\nElena: Thank you for sharing with me today. Remember, your experiences matter.")
            break

        processed_text = preprocess_text(user_input)
        emotion = model.predict([processed_text])[0].lower()

        responses = response_templates.get(emotion, [
            "Thank you for sharing that. Could you help me understand more about your experience?",
            "I appreciate you opening up about this. Would you like to explore it further?"
        ])
        print(f"\nElena: {random.choice(responses)}\n")