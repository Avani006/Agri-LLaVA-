import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

# ----------------------------
# ✅ CONFIGURATION
# ----------------------------
# Use your local path once you've downloaded the model, e.g.:
# MODEL_ID = "checkpoints/llava-1.5-7b-hf"
# Otherwise, use the online HF repo:
MODEL_ID = "llava-hf/llava-1.5-7b-hf"

# Auto-detect device (GPU if available, else CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# ----------------------------
# ✅ LOAD MODEL + PROCESSOR (only once)
# ----------------------------
print(f"\n🚀 Loading model on {DEVICE.upper()}... (first time may take a while)\n")
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = LlavaForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
    device_map="auto" if DEVICE == "cuda" else None,
    low_cpu_mem_usage=True,
)
print("✅ Model loaded successfully!\n")

# ----------------------------
# ✅ FUNCTION: Run inference once model is loaded
# ----------------------------
def ask_question(image_path, question):
    """Run inference on one image + question."""
    print(f"🖼️  Image: {image_path}")
    print(f"❓ Question: {question}")

    # Load and prepare the image
    image = Image.open(image_path).convert("RGB")

    # Build conversation (chat template)
    conversation = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
    ]

    # Process text + image together
    inputs = processor(
        text=processor.apply_chat_template(conversation, add_generation_prompt=True),
        images=image,
        return_tensors="pt"
    )

    if DEVICE == "cuda":
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Generate response
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)

    # Decode and print response
    answer = processor.decode(output_ids[0], skip_special_tokens=True)
    final_answer = answer.split("ASSISTANT:")[-1].strip()
    print(f"\n🟢 Model answer:\n{final_answer}\n{'-'*70}\n")


# ----------------------------
# ✅ LOOP FOR MULTIPLE QUESTIONS
# ----------------------------
if __name__ == "__main__":
    print("🌾 Agri-LLaVA ready! You can test multiple images/questions.\n")

    while True:
        image_path = input("Enter image path (or 'exit' to quit): ").strip()
        if image_path.lower() == "exit":
            print("\n👋 Exiting Agri-LLaVA. Goodbye!\n")
            break

        question = input("Enter your question about this image: ").strip()
        ask_question(image_path, question)
