# Assignment 03: Multimodal AI Model Exploration & Web Application

This project implements the assignment deliverables:

- A Jupyter notebook for exploring multimodal AI models.
- A Streamlit web app where users can try text, image, audio, video, and image-generation workflows.
- Shared provider helpers for OpenRouter and Hugging Face APIs.

## Modalities Covered

| Modality | Provider | Default model | Where used |
| --- | --- | --- | --- |
| Text -> Text | OpenRouter | `qwen/qwen-2.5-72b-instruct` | Notebook and Text tab |
| Image -> Text | OpenRouter | `qwen/qwen2.5-vl-72b-instruct` | Notebook, Image tab, Video tab |
| Image -> Text | Hugging Face | `Salesforce/blip-image-captioning-large` | Notebook and Image tab fallback |
| Audio -> Text | Hugging Face | `openai/whisper-large-v3-turbo` | Notebook and Audio tab |
| Text -> Image | Hugging Face | `stabilityai/stable-diffusion-xl-base-1.0` | Notebook and Generate Image tab |
| Video -> Text | OpenRouter vision | `qwen/qwen2.5-vl-72b-instruct` | Notebook and Video tab |

## Setup With uv

This project was created for `uv 0.11.6` and Python 3.12.

```powershell
uv sync
```

Create a `.env` file from `.env.example` and fill in your API keys:

```powershell
Copy-Item .env.example .env
```

Required variables:

```text
OPENROUTER_API_KEY=...
HF_TOKEN=...
```

## Run the Web App

```powershell
uv run streamlit run app.py
```

The app opens at:

```text
http://localhost:8501
```

## Notebook Kernel Setup

Register the UV environment as a Jupyter kernel:

```powershell
uv run python -m ipykernel install --user --name="assignment-03" --display-name="Python (Assignment 03 UV)"
```

Then open:

```text
notebooks/multimodal_model_exploration.ipynb
```

Choose the kernel named `Python (Assignment 03 UV)`.

## How Each Workflow Works

Text prompts are sent to OpenRouter through an OpenAI-compatible chat completion endpoint.

Images can be analyzed either with an OpenRouter vision model or a Hugging Face image-captioning model.

Audio files are sent to a Hugging Face automatic speech recognition model and returned as transcribed text.

Videos are processed locally by extracting representative frames with OpenCV, then those frames are sent to a vision-language model for summary.

Image generation sends a text prompt to the Hugging Face inference API and displays the returned image bytes.

## Notes and Limitations

- API calls require valid provider keys.
- Some Hugging Face models may need a short cold-start time on first request.
- If a default model is unavailable in your account or region, override it in `.env`.
## Hugging Face DNS Troubleshooting

If Hugging Face calls fail with an error like this:

```text
Failed to resolve 'api-inference.huggingface.co'
```

the project code is running, but the local network cannot resolve or reach the Hugging Face Inference API domain. This affects these workflows:

- Hugging Face image captioning: `Salesforce/blip-image-captioning-large`
- Audio transcription: `openai/whisper-large-v3-turbo`
- Text-to-image generation: `stabilityai/stable-diffusion-xl-base-1.0`

OpenRouter-based workflows can still be demonstrated separately:

- Text -> Text
- Image -> Text using OpenRouter vision
- Video -> Text using extracted frames plus OpenRouter vision

Recommended checks:

```powershell
nslookup api-inference.huggingface.co
```

```powershell
uv run python -c "import socket; print(socket.gethostbyname('api-inference.huggingface.co'))"
```

If these fail, try another network, disable or adjust VPN/proxy settings, check firewall/security software, or use a mobile hotspot. Once DNS works, rerun the notebook/app cells without changing the code.
