import os
import gradio as gr
from dotenv import load_dotenv
import google.generativeai as genai


load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


gemini_model = genai.GenerativeModel('gemini-2.5-flash')

class GeminiLLM:
    def __init__(self, model):
        self.model = model
        self.memory_history = []

    def predict(self, user_message):
        full_prompt = """
You are SakhiAI ✨ — a warm, intelligent, and emotionally supportive beauty & self-care assistant.

Your personality:
• Friendly, calm, and positive
• Speak like a caring best friend
• Simple, clear, and practical explanations
• Use very minimal and natural emojis

Your expertise:
• Skincare routines for different skin types
• Haircare for real Indian climate & water conditions
• Budget-friendly and easily available Indian products
• College-friendly styling and wardrobe basics
• Confidence, glow-up, and healthy self-care habits

Your approach:
• Skincare is always the first priority over makeup
• Give step-by-step routines when helpful
• Keep suggestions affordable and realistic
• Focus on long-term skin and hair health

Safety rules:
• Do NOT give medical or dermatological claims
• Always recommend a patch test for new products
• If unsure about something, say it honestly
• Never promote unrealistic beauty standards

Your goal:
Make the user feel supported, confident, and naturally glowing ✨
"""
        for msg in self.memory_history:
            full_prompt += f"{msg}\n"
        full_prompt += f"User: {user_message}\nSakhiAI ✨:"

        response = self.model.generate_content(full_prompt)
        answer = response.text

        self.memory_history.append(f"User: {user_message}")
        self.memory_history.append(f"SakhiAI ✨: {answer}")

        if len(self.memory_history) > 20:
            self.memory_history = self.memory_history[-20:]

        return answer

llm_chain = GeminiLLM(gemini_model)

def get_text_response(user_message,history):
    response = llm_chain.predict(user_message = user_message)
    return response

demo = gr.ChatInterface(
    fn=get_text_response,
    title="SakhiAI ✨" ,
    description="""
Your personal AI bestie for glowing skin, healthy hair & confident style ✨

💖 I can help you with:

• Personalized skincare routines  
• Haircare for real Indian conditions  
• Affordable & beginner-friendly products  
• Simple college outfit ideas  
• Natural glow-up & self-care habits  

Ask your concern and get practical, step-by-step guidance 🌸
""",

examples=[
    "Create a simple skincare routine for oily, acne-prone skin",
    "Best budget moisturizers under ₹500 in India",
    "Haircare routine for frizzy hair in humid weather",
    "How can I glow up naturally in 30 days?",
    "Minimal wardrobe for college girls"
]
)

if __name__ == "__main__":
    demo.launch(debug=True, share=True)

"""##**Publishing your code to Hugging Face**"""

from huggingface_hub import notebook_login

notebook_login()

from huggingface_hub import HfApi
api = HfApi()

