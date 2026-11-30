# Doblaje automático al español

Dobla películas al español de forma automática, con una voz distinta para cada personaje, mediante
transcripción, traducción y síntesis de voz con IA.

📖 [Cómo funciona (explicación visual)](https://segoedu.github.io/autodoblaje-es/como-funciona.html)

**Requisitos:** servidor Linux con GPU NVIDIA, `ffmpeg`, Python 3 y unos 45 GB libres.

## 1. Clonar e instalar
En una terminal del servidor (por SSH o en JupyterLab: **File → New → Terminal**):
```bash
git clone https://github.com/segoedu/autodoblaje-es.git
cd autodoblaje-es
bash instalar.sh
```
`instalar.sh` crea entornos separados para cada modelo (faster-whisper, Hy-MT2 e IndexTTS 2.5) para
que sus dependencias no choquen. Si pip choca con el `torch` del sistema, usa un entorno propio:
`python -m venv venv && source venv/bin/activate && bash instalar.sh`.

Copia después el vídeo a esa carpeta, por ejemplo: `scp video.mkv usuario@servidor:~/autodoblaje-es/`.

## 2. Claves y licencias
- **Hugging Face (obligatorio, para distinguir personajes):** crea un token *read* en
  https://huggingface.co/settings/tokens y acepta las condiciones de
  https://huggingface.co/pyannote/speaker-diarization-community-1
- **Claude (opcional, mejor traducción):** clave de https://platform.claude.com. Coste aproximado por
  película: 1–3 USD. Sin clave se usa Hy-MT2-7B de Tencent, gratis y en la GPU.
- **Licencias de voz:** IndexTTS 2.5 solo permite uso personal sin pedir permiso a bilibili; XTTS v2
  tiene licencia no comercial ([CPML](https://coqui.ai/cpml)).

```bash
export HF_TOKEN=hf_xxxxxxxx
export ANTHROPIC_API_KEY=sk-ant-xxxxxxxx    # opcional
export COQUI_TOS_AGREED=1                   # si aceptas la licencia de XTTS
python doblar.py --diagnostico              # todo debe salir [OK]
```

## 3. Prueba con 3 minutos
```bash
python doblar.py video.mkv --inicio 00:20:00 --duracion 180
```
Revisa `salida/video_prueba_.../prueba.mp4`. El log indica cuánto tarda cada etapa: multiplica por
~40 para estimar la película entera.

## 4. Película completa
```bash
nohup python doblar.py video.mkv > doblaje.log 2>&1 &
tail -f doblaje.log
```
Sigue funcionando aunque cierres la terminal. Resultado: `salida/video.ES.mkv` (vídeo original con
pista de audio y subtítulos en español añadidos).

## 5. Revisar y corregir
Cada etapa guarda su resultado en `salida/video/`; si algo se corta, relanza el mismo comando y continúa.
- `--hasta traducir` para revisar la traducción en `segmentos.json` (campo `text_es`) antes de generar voces.
- `voces.json`: un bloque por personaje (`H00` = el que más habla); `referencia` es la muestra de voz que se clona.
- Tras editar: `python doblar.py video.mkv --desde tts` (solo se regeneran las frases cambiadas).
- Si detecta demasiados o pocos personajes: `--hablantes N` (o `--min-hablantes` / `--max-hablantes`)
  con `--desde diarizar`.

## Opciones útiles
| Opción | Efecto |
|---|---|
| `--motor-voz indextts/xtts/edge` | Motor de voz (por defecto IndexTTS 2.5) |
| `--emocion 0.8` | Cuánto copiar la emoción de la frase original (0–1) |
| `--muestra-timbre espanol` | Acento más nativo, a cambio de menos emoción |
| `--traductor claude/hymt/google/nllb` | Forzar traductor (por defecto Claude si hay clave, si no Hy-MT2) |
| `--variante es` | Español de España en vez de latino neutro |
| `--voz-original 0.15` | Deja el diálogo original muy bajo debajo (estilo voice-over) |
| `--max-velocidad 1.5` | Permite acelerar más las frases largas |
| `--modelo-hymt tencent/Hy-MT2-1.8B` | Traductor más pequeño si falta memoria de GPU |
| `--modelo-whisper medium` | Transcripción más ligera si falta memoria de GPU |
| `--sin-separar` | Si Demucs falla: doblaje sobre el original atenuado |

## Problemas frecuentes
- Errores de CUDA/cuDNN (`cublasLtGetVersion`, `libcudnn*.so.9`…): vuelve a ejecutar `bash instalar.sh`.
- IndexTTS no se instala: usa `--motor-voz xtts` mientras tanto.
- "Rubber Band no disponible": `apt install rubberband-cli` (si no, se usa atempo automáticamente).
