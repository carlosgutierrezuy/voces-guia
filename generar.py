"""Genera una muestra de voz: python generar.py <tono> <acento>"""
import json, sys, time
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

tono, acento = sys.argv[1:3]
datos = json.loads(Path("frases.json").read_text(encoding="utf-8"))
torch.manual_seed(23)
modelo = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32)
inicio = time.time()
audios, hz = modelo.generate_voice_design(
    text=" ".join(datos["muestra"]), language="Spanish",
    instruct=f"{datos['tonos'][tono]} {datos['acentos'][acento]}")
Path("salida").mkdir(exist_ok=True)
sf.write(f"salida/nara_{tono}_{acento}.wav", audios[0], hz)
print(f"{len(audios[0]) / hz:.1f} s de audio en {time.time() - inicio:.0f} s")
