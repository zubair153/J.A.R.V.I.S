 <div align="center">

<h1>J.A.R.V.I.S. – Personal AI Assistant</h1>

### Your intelligence. Your hardware.

A personal AI assistant inspired by Iron Man's J.A.R.V.I.S.,  
built to run on your own hardware.

**Local AI · Voice Interaction · Smart Home · System Automation · Python**

<br>

<img src="Red.png" alt="J.A.R.V.I.S. Crimson Energy Core" width="48%">
<img src="Blue.png" alt="J.A.R.V.I.S. Blue Arc Reactor" width="48%">

<br>

**CRIMSON ENERGY CORE**　　　　 **BLUE ARC REACTOR**

<br>

[Features](#features) · [Installation](#installation) · [LM Studio](#1-lm-studio-recommended) · [Ollama](#2-ollama-alternative)

[Voice Setup](#speech-recognition-stt) · [TTS Setup](#text-to-speech-tts) · [Hardware](#hardware)

</div>

---



## Overview

J.A.R.V.I.S. is a personal AI assistant designed to run on your own hardware.

The project combines local language models, speech recognition, text-to-speech, system automation and a futuristic desktop interface.

The goal is to create an assistant that can understand natural language, remember relevant conversation context, interact with your computer and control connected services.

Unlike cloud-dependent assistants, J.A.R.V.I.S. is designed around local processing and user-controlled infrastructure.

**No subscription. No mandatory cloud AI. Your own assistant on your own hardware.**

## Features

### AI & Conversation
- Local LLM integration through LM Studio.
- Optional Ollama-based model serving where supported by the configured provider.
- Natural German conversations.
- Conversation context and dialogue memory.
- One main chat model instead of multiple competing chat models.
- Local deterministic handling for simple system commands.

### Voice Assistant
- F9 push-to-talk.
- Hold the key to record and release to send.
- Speech-to-Text through Vosk.
- Text-to-Speech through Home Assistant.
- Voice feedback and audio-reactive states.
- Separate microphone and speaker configuration.

### System Automation
- System information and monitoring.
- Application launching.
- Volume control.
- Extensible tool system.
- Local system commands.
- Optional integrations through MCP.

### Smart Home & RGB
- Home Assistant integration.
- MQTT support.
- OpenRGB integration.
- Reactive lighting effects for supported devices.

### Desktop Interface
- PyQt6 desktop application.
- Iron Man-inspired visual design.
- Central animated AI Energy Core.
- Dark HUD interface with amber/orange accents.
- IDLE, LISTENING, THINKING, SPEAKING and ERROR states.

---

# Hardware

## Development PC

J.A.R.V.I.S. is developed and tested on the following hardware:

| Component | Hardware |
|---|---|
| CPU | AMD Ryzen 5 2400G |
| GPU | Sapphire Radeon RX 480 Nitro+ |
| GPU Memory | 4 GB GDDR5 |
| RAM | 16 GB |
| Operating System | Arch Linux |
| Desktop Environment | KDE Plasma |
| GUI Framework | PyQt6 |

The project is designed to work on relatively limited hardware.

Model performance and memory consumption depend on model size, quantization, context length and GPU offloading.

## Additional Hardware

The voice infrastructure can run separately from the main PC.

| Device | Role |
|---|---|
| Raspberry Pi 4 | Home Assistant and voice services |
| Vosk | Speech recognition |
| Home Assistant Wyoming | Speech service communication |
| Home Assistant Pico TTS | Speech synthesis |
| OpenRGB-compatible devices | RGB lighting |

This architecture keeps speech recognition and speech synthesis off the main PC when configured through the Raspberry Pi.

---

# Installation

## Requirements

- Linux, Windows or macOS (depending on package and platform support).
- Python 3.11 or newer for source installations.
- A local model server.
- A compatible chat model.
- Microphone and speakers for voice interaction.
- Optional: Home Assistant, Raspberry Pi and OpenRGB.

## Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd jarvis-pico
```

## Start from source on Linux

```bash
bash scripts/run_desktop_app.sh
```

The launcher prepares the Python environment and starts the desktop application.

Use the launcher included in your checkout rather than manually starting individual Python modules.

---

# Local AI Model Setup

J.A.R.V.I.S. uses a local model server for language generation.

There are two possible approaches:

1. LM Studio – recommended for the current configuration.
2. Ollama – alternative model server, if supported by the selected Jarvis provider configuration.

Only one chat model should be used at a time.

## 1. LM Studio (Recommended)

LM Studio provides a graphical interface for downloading and running local language models.

### Step 1 – Install LM Studio

Download LM Studio:

https://lmstudio.ai/

Install and start the application.

### Step 2 – Download a model

Search for:

`LiquidAI/LFM2.5-1.2B-Instruct`

Choose the GGUF version and the desired quantization.

Current development model:

| Setting | Value |
|---|---|
| Model | LFM2.5-1.2B-Instruct |
| Format | GGUF |
| Quantization | Q8_0 |
| Approximate file size | 1.25 GB |
| Role | Main chat model |

The model file size is not the same as its total runtime memory requirement.

### Step 3 – Load the model

1. Open the model in LM Studio.
2. Load it into memory.
3. Open the Developer / Local Server section.
4. Start the local OpenAI-compatible server.
5. Check that the server is listening.

Current development configuration:

```text
Host: localhost
Port: 8888
API endpoint: http://localhost:8888/v1
```

LM Studio commonly uses port 1234 by default. This project currently uses port 8888, so make sure the Jarvis configuration and LM Studio server use the same port.

### Step 4 – Configure Jarvis

Open:

```text
~/.config/jarvis/config.json
```

Set the chat model and endpoint to match your loaded LM Studio model.

Current model configuration:

```json
{
  "llm_chat_model": "lfm2.5-1.2b-instruct",
  "ollama_chat_model": "lfm2.5-1.2b-instruct",
  "fast_model": "lfm2.5-1.2b-instruct",
  "llm_base_url": "http://localhost:8888/v1"
}
```

The model identifier must match the model ID exposed by your LM Studio server. If LM Studio reports a different ID, use that exact ID.

Restart Jarvis after changing the configuration.

### Step 5 – Test the connection

Try  questions:

Check the Jarvis logs for the configured endpoint and successful model responses.

### Parallel Requests

For a small local setup, start with one concurrent prediction if your LM Studio version exposes that setting.

This avoids unnecessary simultaneous model workloads.

---

## 2. Ollama (Alternative)

Ollama is another way to run language models locally.

Website:

https://ollama.com/

### Step 1 – Install Ollama

On Linux, follow the official installation instructions:

https://ollama.com/download

Check the installation:

```bash
ollama --version
```

### Step 2 – Download a model

For example:

```bash
ollama pull qwen3:0.6b
```

List available models:

```bash
ollama list
```

### Step 3 – Start Ollama

```bash
ollama serve
```

The default local API endpoint is:

```text
http://localhost:11434
```

### Step 4 – Configure Jarvis

Choose the Ollama provider in Jarvis if your current version exposes it.

Use the model name returned by:

```bash
ollama list
```

For an OpenAI-compatible provider, configure the appropriate compatible endpoint only if that provider is supported by your Jarvis configuration.

**Important:** Do not configure LM Studio and Ollama as two simultaneously active chat backends. Choose one provider and make sure its endpoint and model ID match.

### LM Studio vs. Ollama

| Feature | LM Studio | Ollama |
|---|---|---|
| Local inference | Yes | Yes |
| Graphical interface | Yes | Optional |
| Model downloads | Yes | Yes |
| Local API | Yes | Yes |
| Model management | GUI | CLI / API |
| Current Jarvis setup | Recommended | Alternative |

---

# Speech Recognition (STT)

Speech-to-Text converts spoken language into text.

J.A.R.V.I.S. uses Vosk through Home Assistant's Wyoming integration.

This allows speech recognition to run on a separate device instead of using the main PC's CPU or GPU.

## Architecture

```text
Microphone
    |
    v
Jarvis Desktop
    |
    v
Home Assistant / Wyoming
    |
    v
Vosk Speech Recognition
    |
    v
Recognized Text
    |
    v
Jarvis AI
```

## Step 1 – Prepare Home Assistant

Install Home Assistant on your Raspberry Pi or another supported system.

https://www.home-assistant.io/installation/

## Step 2 – Install Wyoming and Vosk

Install the Wyoming integration in Home Assistant and configure a Vosk speech-to-text service.

Official projects:

- Home Assistant: https://www.home-assistant.io/
- Wyoming: https://github.com/rhasspy/wyoming
- Vosk: https://alphacephei.com/vosk/

Choose a German Vosk model if you primarily speak German.

The Vosk service must be reachable from the computer running Jarvis.

## Step 3 – Configure the connection

Jarvis needs the IP address and port of the Wyoming speech service.

Example:

```text
Host: YOUR_RASPBERRY_PI_IP
Port: 10400
Engine: Home Assistant Vosk
```

Replace the example IP with your Raspberry Pi's actual local IP address.

Make sure both devices can communicate over your local network and that the required port is reachable.

## Step 4 – Test speech recognition

Start Jarvis and hold F9.

1. Press F9 to start recording.
2. Speak a sentence.
3. Release F9 to send it.
4. Check the transcript in the activity logs.

Example:

```text
Jarvis, how is the weather today?
```

The recognized text should appear in the logs before the AI processes the request.

---

# Text-to-Speech (TTS)

Text-to-Speech converts Jarvis responses into spoken audio.

The current development setup uses Home Assistant Pico TTS on the Raspberry Pi.

This keeps speech synthesis separate from the main PC.

## Architecture

```text
Jarvis AI Response
        |
        v
Home Assistant TTS
        |
        v
Pico Speech Engine
        |
        v
Generated Audio
        |
        v
Jarvis Desktop Speakers
```

## Step 1 – Configure Home Assistant TTS

Install and configure the supported Home Assistant Pico TTS integration or service.

Check that the TTS service is available in Home Assistant.

## Step 2 – Configure Jarvis

Open Jarvis Settings and select:

```text
Text-to-Speech: Home Assistant
```

Configure the required Home Assistant connection, credentials and TTS entity according to your installation.

## Step 3 – Test speech output

Ask Jarvis:

```text
Hello Jarvis, introduce yourself.
```

Jarvis should generate a response, send it to Home Assistant TTS and play the returned audio through the PC's configured audio output.

### STT and TTS are separate

| Component | Technology | Purpose |
|---|---|---|
| STT | Vosk | Understand speech |
| Communication | Wyoming | Connect speech services |
| TTS | Pico | Generate speech |
| AI | LFM2.5 | Generate answers |
| Playback | PC audio | Play Jarvis voice |

---

# Push-to-Talk

J.A.R.V.I.S. supports physical push-to-talk using F9.

The default interaction is:

```text
Press F9
   |
   v
Start recording
   |
   v
Speak
   |
   v
Release F9
   |
   v
Send transcript to Jarvis
   |
   v
Generate response
   |
   v
Speak response
```

The microphone remains closed when Jarvis is idle in exclusive PTT mode.

This avoids continuously recording audio when the assistant is not being used.

---

# Desktop Interface – Energy Core

The desktop interface is inspired by the holographic technology from Iron Man.

The central Energy Core is the visual focus of the application.

### Visual states

| State | Description |
|---|---|
| IDLE | Calm core animation |
| LISTENING | Red listening effect |
| THINKING | Processing animation |
| SPEAKING | Audio-reactive core |
| ERROR | Error indication |

The interface uses PyQt6 and is designed to remain lightweight.

---

# OpenRGB Integration

J.A.R.V.I.S. includes an optional OpenRGB integration.

It can control compatible keyboards, mice and other RGB devices.

Official website:

https://openrgb.org/

The integration uses the local OpenRGB SDK server.

Default connection:

```text
Host: 127.0.0.1
Port: 6742
```

Current intended lighting behaviour:

- IDLE: Uses the selected core theme.
- LISTENING: Red.
- THINKING: Dedicated processing effect.
- SPEAKING: Brightness reacts to TTS audio.
- ERROR: Red error effect.

Enable the integration in Jarvis Settings.

Device support depends on OpenRGB, device firmware and operating-system permissions. A running OpenRGB server does not necessarily mean that all devices have been detected.

---

# Project Structure

The project is organized into separate components for the desktop application, AI communication, voice services and integrations.

```text
jarvis-pico/
|
├── src/
|   └── ...
|
├── scripts/
|   ├── run_desktop_app.sh
|   └── ...
|
├── docs/
|   └── ...
|
├── tests/
|   └── ...
|
└── README.md
```

The exact structure may change during development.

---

# Configuration

Most settings can be changed through the Jarvis Settings interface.

The main configuration file is:

```text
~/.config/jarvis/config.json
```

Important configuration areas include:

- Chat model and API endpoint.
- Speech recognition.
- Text-to-speech.
- Audio input and output.
- Push-to-talk.
- Home Assistant.
- OpenRGB.
- Performance settings.
- Optional integrations.

Make a backup before manually editing the configuration:

```bash
cp ~/.config/jarvis/config.json \
   ~/.config/jarvis/config.json.backup
```

Restart Jarvis after changing settings that are loaded only at startup.

---

# Performance and Resource Usage

J.A.R.V.I.S. is developed with limited hardware resources in mind.

The current setup separates different workloads:

| Workload | Runs on |
|---|---|
| Language model | Main PC / GPU or CPU |
| Speech recognition | Raspberry Pi |
| Speech synthesis | Raspberry Pi |
| Desktop interface | Main PC |
| RGB control | Main PC |
| Smart home | Raspberry Pi |

Actual resource consumption depends on the selected model, quantization, context length and inference settings.

A smaller model does not automatically mean lower total memory usage in every configuration.

For systems with limited VRAM:

- Use a model appropriate for the available memory.
- Avoid loading multiple chat models.
- Start with a small context window.
- Monitor GPU temperature and memory usage.
- Keep speech services on separate hardware when possible.

---

# Troubleshooting

## LM Studio connection failed

Check:

1. Is LM Studio running?
2. Is the model loaded?
3. Is the local server running?
4. Does the port match the Jarvis configuration?
5. Does the model ID match?

Check the API endpoint:

```bash
curl http://localhost:8888/v1/models
```

If the server uses another port, replace `8888` with the configured port.

## Ollama connection failed

Check the service:

```bash
ollama list
```

Check the local API:

```bash
curl http://localhost:11434/api/tags
```

Make sure Jarvis is configured for the correct provider and model.

## Speech recognition does not work

Check:

- Is the microphone available?
- Is the selected input device correct?
- Is the Wyoming service running?
- Is the Raspberry Pi reachable?
- Is the configured port correct?
- Does the Vosk service have a German model loaded?

## Jarvis does not speak

Check:

- Is Home Assistant reachable?
- Is the Pico TTS service available?
- Is the TTS entity correctly configured?
- Can the PC play audio?
- Is the selected output device correct?

## OpenRGB does not detect devices

Check:

- Is the OpenRGB SDK server running?
- Is the port correct?
- Are the devices supported?
- Does OpenRGB have permission to access the USB/HID devices?

Jarvis can continue running without RGB devices.

---

# Development Status

J.A.R.V.I.S. is actively developed.

Current development goals:

- More natural German conversations.
- Better context handling.
- More reliable tool selection.
- Improved speech recognition.
- Faster local inference.
- Better resource management.
- Improved Energy Core animations.
- More reliable smart-home integration.

Features and configuration options may change as development continues.

---

# Privacy

Local processing is a core design goal.

- Local language models can run without sending prompts to a cloud AI provider.
- Speech recognition can run on your own Raspberry Pi.
- TTS can run through your local Home Assistant installation.
- Conversation memory is stored locally.
- External web search and connected services require network access.

The privacy characteristics depend on the configured model server, integrations and tools.

---

# Philosophy

J.A.R.V.I.S. is more than a chatbot.

The goal is to build a personal assistant that can listen, understand, communicate, remember relevant information and interact with the real world.

Inspired by Iron Man.

Built with Python.

Powered by local AI.

Designed for your own hardware.

<div align="center">

### J.A.R.V.I.S.

**Your intelligence. Your hardware. Your assistant.**

</div>
