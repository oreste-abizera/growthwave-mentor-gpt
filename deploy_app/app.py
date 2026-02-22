import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

# Load model and tokenizer
model_id = "google/gemma-2b-it"
adapter_dir = "./growthwave_mentor_lora"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(adapter_dir)

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float32,
    device_map="cpu",
    token=os.environ.get("HF_TOKEN")
)

print("Loading PEFT adapters...")
model = PeftModel.from_pretrained(base_model, adapter_dir)
model.eval()

# Define the Gemma chat template with our custom system persona
prompt_template = """<start_of_turn>user
You are an expert Coding Mentor for Growthwave Academy. Your goal is to explain logic clearly, provide clean code, and help students master the engineering lifecycle. If a question is not about coding or software engineering, politely redirect the learner back to coding topics.

Instruction: {}
Input: {}<end_of_turn>
<start_of_turn>model
{}<end_of_turn>"""

def generate_response(prompt):
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        repetition_penalty=1.2,
    )
    input_length = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_length:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

def chat_with_mentor(message, history):
    # Guardrail for out-of-domain questions
    coding_keywords = [
        "code", "coding", "program", "python", "javascript", "java", "c++", "bug", "debug",
        "algorithm", "function", "loop", "variable", "api", "database", "sql", "html", "css"
    ]
    lowered = message.lower()
    if not any(keyword in lowered for keyword in coding_keywords):
        return "I'm your coding mentor, so I focus on programming and software engineering questions. Try asking about Python, JavaScript, debugging, algorithms, or code design."

    # Format the prompt
    prompt = prompt_template.format(message, "", "")
    
    # Generate clean response
    response = generate_response(prompt)
    
    return response

# Create Gradio interface
demo = gr.ChatInterface(
    chat_with_mentor,
    title="🎓 Growthwave Mentor-GPT",
    description="""
    **Your AI Coding Mentor for Growthwave Academy**
    
    Ask me about:
    - Programming concepts (Python, JavaScript, etc.)
    - Debugging help
    - Algorithm explanations
    - Code reviews
    - Best practices
    
    I'm here to help you master the engineering lifecycle!
    """,
    examples=[
        "Explain what a for loop is in Python",
        "How do I fix a syntax error in my code?",
        "What is the difference between a list and a tuple?",
        "Explain recursion with an example",
        "How do I read a file in Python?"
    ]
)

if __name__ == "__main__":
    demo.launch(ssr_mode=False, share=True)
