from app.inference import MiniGPTInference

# Initialize the inference engine
generator = MiniGPTInference()

print("MiniGPT inference engine loaded!")

# Generate text
prompt = "Alice was"

generated_text = generator.generate_text(
    prompt=prompt,
    max_new_tokens=300
)

print("\nPrompt:", prompt)
print("\nGenerated text:")
print(generated_text)