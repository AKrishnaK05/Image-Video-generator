# AI Image & Video Generator (Colab / Local)

🚀 A powerful Gradio-based web application for generating high-quality images and videos using state-of-the-art AI models.

## 🌟 Features

- **Text-to-Image**: Uses **SDXL-Lightning** (4-step) for extremely fast, high-quality image generation.
- **Text-to-Video**: Uses **Zeroscope V2** for cinematic text-to-video generation.
- **Optimized for Colab**: Seamless integration with Google Colab T4 GPUs.
- **Gradio UI**: A clean, tabbed interface for a smooth user experience.

## 🛠️ Installation & Usage

### ☁️ Option 1: Google Colab (Recommended)

1. Open a new notebook on [Google Colab](https://colab.research.google.com/).
2. Change the runtime to **T4 GPU** (Runtime > Change runtime type).
3. Copy the code from `app.py` into a cell.
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Run the cell and click the public Gradio link.

### 💻 Option 2: Local Installation

> [!WARNING]
> Running these models locally requires a high-end GPU (min 8GB-12GB VRAM recommended).

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/image-video-generator.git
   cd image-video-generator
   ```
2. Create a virtual environment and install requirements:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python app.py
   ```

## 🎥 Models Used

- **Image Generation**: [ByteDance/SDXL-Lightning](https://huggingface.co/ByteDance/SDXL-Lightning)
- **Video Generation**: [zerspense/zeroscope_v2_576w](https://huggingface.co/cerspense/zeroscope_v2_576w)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
