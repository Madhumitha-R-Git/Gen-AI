"""
Text-to-Image Generator using Hugging Face InferenceClient
Modern, simple approach - no local GPU needed!
"""

import gradio as gr
import os
from huggingface_hub import InferenceClient
from PIL import Image
from dotenv import load_dotenv
load_dotenv()
# Configuration
# Get your token from: https://huggingface.co/settings/tokens
HF_TOKEN = os.getenv('HF_TOKEN')

# Available models
MODELS = {
    "Stable Diffusion XL": "stabilityai/stable-diffusion-xl-base-1.0",
    "Stable Diffusion 2.1": "stabilityai/stable-diffusion-2-1",
    "Stable Diffusion 1.5": "runwayml/stable-diffusion-v1-5",
    "OpenJourney": "prompthero/openjourney",
    "Realistic Vision": "SG161222/Realistic_Vision_V2.0",
}

def validate_token():
    """Check if the API token is properly configured"""
    if HF_TOKEN == "your_huggingface_token_here":
        return False, "⚠️ API token not configured!"
    if not HF_TOKEN.startswith("hf_"):
        return False, "⚠️ Invalid token format! Token should start with 'hf_'"
    if len(HF_TOKEN) < 20:
        return False, "⚠️ Token seems too short. Please check it."
    return True, "✓ Token format looks good"


def generate_image(prompt, negative_prompt="", model_choice="Stable Diffusion XL", width=512, height=512):
    """
    Generate an image from a text prompt using Stable Diffusion
    
    Parameters:
    - prompt: The text description of what you want to generate
    - negative_prompt: Things you DON'T want in the image
    - model_choice: Which Stable Diffusion model to use
    - width: Image width (512, 768, or 1024)
    - height: Image height (512, 768, or 1024)
    """
    
    # Validate token first
    token_valid, token_msg = validate_token()
    if not token_valid:
        return None, f"{token_msg}\n\n📝 How to fix:\n1. Go to https://huggingface.co/settings/tokens\n2. Click 'New token'\n3. Copy the token (starts with 'hf_')\n4. Paste it in the code where it says 'your_huggingface_token_here'\n5. Save and run again"
    
    if not prompt.strip():
        return None, "⚠️ Please enter a prompt!"
    
    try:
        # Initialize the InferenceClient
        client = InferenceClient(
            provider="nscale",  # Use nscale provider (fast and reliable)
            api_key=HF_TOKEN
        )
        
        # Get the selected model
        model_id = MODELS[model_choice]
        
        print(f"Generating image with {model_choice}...")
        print(f"Prompt: {prompt}")
        
        # Generate the image
        image = client.text_to_image(
            prompt,
            model=model_id,
            width=width,
            height=height,
            negative_prompt=negative_prompt if negative_prompt else None
        )
        
        return image, f"✅ Image generated successfully!\n\nPrompt: {prompt}\nModel: {model_choice}\nSize: {width}x{height}"
        
    except Exception as e:
        error_msg = str(e)
        
        # Handle specific errors
        if "401" in error_msg or "unauthorized" in error_msg.lower():
            return None, "🔑 Authentication failed!\n\nYour API token is invalid or expired.\n\nPlease:\n1. Go to https://huggingface.co/settings/tokens\n2. Create a new token\n3. Update HF_TOKEN in the code"
        
        elif "404" in error_msg:
            return None, f"❌ Model not found: {model_choice}\n\nTry selecting a different model from the dropdown."
        
        elif "503" in error_msg or "loading" in error_msg.lower():
            return None, "⏳ Model is loading (cold start)...\n\nPlease wait 30-60 seconds and try again."
        
        elif "rate limit" in error_msg.lower():
            return None, "⏱️ Rate limit exceeded!\n\nPlease wait a minute before generating another image.\n\nFree tier limits:\n- ~5-10 requests per minute\n- ~100 requests per day"
        
        else:
            return None, f"❌ Error: {error_msg}\n\nTry:\n1. Wait 30 seconds and try again\n2. Select a different model\n3. Check your internet connection"


# Example prompts
example_prompts = [
    ["A serene mountain landscape at sunset with a lake reflection", "", "Stable Diffusion XL", 512, 512],
    ["A cute robot playing with a kitten, digital art", "blurry, low quality", "Stable Diffusion XL", 512, 512],
    ["A futuristic cyberpunk city with neon lights at night", "daytime, bright", "Stable Diffusion XL", 768, 768],
    ["An astronaut riding a horse on mars, photorealistic", "", "Stable Diffusion XL", 512, 512],
    ["A magical forest with glowing mushrooms, fantasy art", "dark, gloomy", "OpenJourney", 512, 512],
]

# Create the Gradio interface
with gr.Blocks(title="AI Image Generator") as demo:
    
    # Header
    gr.Markdown("""
    # 🎨 AI Text-to-Image Generator
    ### Powered by Hugging Face InferenceClient
    
    Generate stunning images from text descriptions using state-of-the-art AI models!
    
    ✨ **No GPU needed** - runs on Hugging Face's cloud servers
    """)
    
    # Token status banner
    token_valid, token_status = validate_token()
    if not token_valid:
        gr.Markdown(f"""
        <div style="padding: 15px; background-color: #fff3cd; border-left: 5px solid #ffc107; border-radius: 5px;">
        <strong>⚠️ Setup Required:</strong> {token_status}
        <br><br>
        <a href="https://huggingface.co/settings/tokens" target="_blank">Click here to get your API token →</a>
        </div>
        """)
    
    with gr.Row():
        with gr.Column(scale=1):
            # Model selection
            model_dropdown = gr.Dropdown(
                choices=list(MODELS.keys()),
                value="Stable Diffusion XL",
                label="🤖 Select Model",
                info="SDXL gives best quality, others are faster"
            )
            
            # Prompt input
            prompt_input = gr.Textbox(
                label="✏️ Prompt (Describe what you want to generate)",
                placeholder="Example: A beautiful sunset over the ocean with dolphins jumping, highly detailed",
                lines=3
            )
            
            # Negative prompt
            negative_prompt_input = gr.Textbox(
                label="🚫 Negative Prompt (Optional - What to avoid)",
                placeholder="Example: blurry, low quality, distorted, ugly",
                lines=2
            )
            
            # Image dimensions
            with gr.Row():
                width_slider = gr.Slider(
                    minimum=256,
                    maximum=1024,
                    value=512,
                    step=128,
                    label="📏 Width",
                    info="Larger = better quality but slower"
                )
                
                height_slider = gr.Slider(
                    minimum=256,
                    maximum=1024,
                    value=512,
                    step=128,
                    label="📏 Height",
                    info="Keep width = height for best results"
                )
            
            # Quick size presets
            gr.Markdown("**Quick Size Presets:**")
            with gr.Row():
                size_512 = gr.Button("512×512 (Fast)", size="sm")
                size_768 = gr.Button("768×768 (Balanced)", size="sm")
                size_1024 = gr.Button("1024×1024 (Best)", size="sm")
            
            generate_btn = gr.Button("🚀 Generate Image", variant="primary", size="lg")
            
            gr.Markdown("""
            ### 💡 Pro Tips:
            - **Be specific**: Add details like style, lighting, mood
            - **Use style keywords**: "digital art", "photorealistic", "oil painting", "cinematic"
            - **Add quality terms**: "highly detailed", "4k", "masterpiece"
            - **Negative prompts**: Exclude unwanted elements
            - **Start with 512×512**: Faster generation, good for testing
            
            ### 📊 Rate Limits (Free Tier):
            - ~5-10 requests per minute
            - ~100 requests per day
            - Generation time: 10-30 seconds
            """)
        
        with gr.Column(scale=1):
            # Output
            output_image = gr.Image(label="Generated Image", type="pil", height=500)
            output_message = gr.Textbox(label="Status", lines=3)
            
            # Download button appears after generation
            download_btn = gr.Button("💾 Download Image", visible=False)
    
    # Example prompts section
    gr.Markdown("---")
    gr.Markdown("### 📝 Try These Example Prompts:")
    gr.Examples(
        examples=example_prompts,
        inputs=[prompt_input, negative_prompt_input, model_dropdown, width_slider, height_slider],
        label="Click any example to load it"
    )
    
    # Setup instructions
    gr.Markdown("---")
    with gr.Accordion("⚙️ Setup & Troubleshooting (Click to expand)", open=False):
        gr.Markdown("""
        ## 🔧 Installation
        
        ```bash
        pip install gradio huggingface_hub pillow
        ```
        
        ## 🔑 Getting Your API Token
        
        1. **Create Hugging Face Account**: Go to [huggingface.co/join](https://huggingface.co/join)
        2. **Navigate to Settings**: Click your profile → Settings
        3. **Access Tokens**: Click "Access Tokens" in left menu
        4. **Create New Token**:
           - Click "New token"
           - Name: "image-generator"
           - Type: "Read"
           - Click "Generate"
        5. **Copy Token**: It starts with `hf_`
        6. **Update Code**: Replace `your_huggingface_token_here` with your token
        
        ## ❓ Common Issues
        
        ### "Token not configured"
        - Make sure you replaced `your_huggingface_token_here` in the code
        - Token should start with `hf_`
        
        ### "Authentication failed"
        - Token might be expired or invalid
        - Create a new token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
        
        ### "Model is loading"
        - First request to a model can take 30-60 seconds (cold start)
        - Wait and try again
        
        ### "Rate limit exceeded"
        - Free tier has limits: ~5-10 per minute, ~100 per day
        - Wait 1-2 minutes before trying again
        
        ### Generation is slow
        - Normal! Takes 10-30 seconds per image
        - Try smaller sizes (512×512) for faster generation
        - Try different models (OpenJourney is faster than SDXL)
        
        ## 🎨 Writing Better Prompts
        
        **Structure**: [Subject] + [Style] + [Details] + [Quality]
        
        **Example**:
        ```
        A majestic lion [subject], 
        oil painting style [style], 
        golden mane, dramatic lighting, savanna background [details],
        highly detailed, 4k, masterpiece [quality]
        ```
        
        **Style Keywords**:
        - Photorealistic, digital art, oil painting, watercolor
        - Cinematic, dramatic lighting, golden hour
        - Concept art, anime style, cartoon
        
        **Quality Boosters**:
        - highly detailed, 4k, 8k, ultra detailed
        - masterpiece, best quality, professional
        - sharp focus, intricate details
        
        ## 📚 Resources
        
        - [Hugging Face Documentation](https://huggingface.co/docs)
        - [Stable Diffusion Guide](https://huggingface.co/docs/diffusers/using-diffusers/sdxl)
        - [Prompt Engineering Tips](https://huggingface.co/docs/diffusers/using-diffusers/write_your_own_pipeline)
        """)
    
    # Size preset buttons
    size_512.click(lambda: (512, 512), outputs=[width_slider, height_slider])
    size_768.click(lambda: (768, 768), outputs=[width_slider, height_slider])
    size_1024.click(lambda: (1024, 1024), outputs=[width_slider, height_slider])
    
    # Generate button
    generate_btn.click(
        fn=generate_image,
        inputs=[prompt_input, negative_prompt_input, model_dropdown, width_slider, height_slider],
        outputs=[output_image, output_message]
    )

# Launch the interface
if __name__ == "__main__":
    print("="*50)
    print("🎨 AI Text-to-Image Generator")
    print("="*50)
    
    # Check token status
    token_valid, msg = validate_token()
    if token_valid:
        print(f"✅ {msg}")
    else:
        print(f"⚠️  {msg}")
        print("\n📝 Setup Instructions:")
        print("1. Get token: https://huggingface.co/settings/tokens")
        print("2. Replace 'your_huggingface_token_here' in code")
        print("3. Restart the app")
        print()
    
    print("Starting Gradio interface...")
    print("="*50)
    
    demo.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=7860
    )