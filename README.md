# Doblaje automático al español (servidor con GPU + JupyterLab)

📖 [Cómo funciona (explicación visual)](https://segoedu.github.io/autodoblaje-es/como-funciona.html)

## 1. Subir los archivos
En JupyterLab, arrastra a una carpeta (p. ej. `~/doblaje/`):
- `doblar.py`, `instalar.sh`
- el vídeo (`.mkv`/`.mp4`). Son 2,3 GB: la subida por el navegador funciona, pero tarda.
  Si tienes SSH, `scp video.mkv usuario@servidor:~/doblaje/` es más rápido.

## 2. Instalar (una vez)
Abre **File → New → Terminal**:
```bash
cd ~/doblaje
bash instalar.sh
```
Crea cuatro entornos que no se mezclan: el principal, `venv-whisper/` (faster-whisper), `venv-mt/`
(Hy-MT2) e `index-tts/` (IndexTTS 2.5). Necesita unos 45 GB libres (`df -h ~`).
Si pip choca con el `torch` que ya trae el servidor, crea un entorno aparte:
`python -m venv venv && source venv/bin/activate && bash instalar.sh`.

## 3. Permisos de modelos
- **Diarización (separar personajes):** crea un token *read* en https://huggingface.co/settings/tokens
  y acepta las condiciones en https://huggingface.co/pyannote/speaker-diarization-community-1
- **IndexTTS 2.5 (voz por defecto):** licencia *bilibili Model Use License Agreement*. Uso personal
  sin problema; para uso comercial hay que pedir permiso a bilibili (indexspeech@bilibili.com).
- **XTTS v2:** licencia no comercial CPML (https://coqui.ai/cpml). Se usa para crear la muestra en
  español de cada personaje (ver abajo) y con `--motor-voz xtts`. Si la aceptas, exporta
  `COQUI_TOS_AGREED=1`.
- **Traducción con Claude (recomendada):** con una clave de https://platform.claude.com, Claude lee el
  guion completo y adapta cada frase al tiempo disponible, manteniendo nombres, tono y trato tú/usted.
  Coste aproximado para una película: 1–3 USD. El guion transcrito se envía a la API de Anthropic.
  Sin clave, se usa **Hy-MT2-7B** de Tencent (gratis, en la GPU, licencia Apache 2.0): ve las frases
  anteriores como contexto y recibe la duración de cada frase. Lo que falle se rellena con NLLB.

```bash
export HF_TOKEN=hf_xxxxxxxx
export ANTHROPIC_API_KEY=sk-ant-xxxxxxxx    # opcional
export COQUI_TOS_AGREED=1
python doblar.py --diagnostico              # todo debe salir [OK]
```

## 4. Prueba con 3 minutos
```bash
python doblar.py "You.Can.See.Everything.2026.1080p.WEBRip.10Bit.DDP5.1.x265-NeoNoir.mkv" \
       --inicio 00:20:00 --duracion 180
```
Revisa `salida/<nombre>_prueba_.../prueba.mp4` (se puede reproducir/descargar desde JupyterLab).
El log marca la hora de cada etapa: multiplicando por ~40 sabes cuánto tardará la película entera.

## 5. Película completa (sigue aunque cierres el navegador)
```bash
nohup python doblar.py "You.Can.See.Everything....mkv" > doblaje.log 2>&1 &
tail -f doblaje.log
```
Resultado: `salida/<nombre>.ES.mkv` (vídeo original + pista de audio y subtítulos en español) y
`salida/<nombre>/audio_es.m4a`. Descarga con clic derecho → Download.

## 6. Qué hace cada mejora
- **Alineado de palabras** (etapa transcribir): un modelo wav2vec2 recoloca cada palabra de Whisper
  en su instante exacto (Whisper falla ±200 ms), y la **diarización exclusiva** de community-1 da un
  solo hablante por instante. Juntas, menos palabras acaban en el personaje equivocado.
- **Hy-MT2** (etapa traducir, sin clave de Claude): traduce viendo las frases anteriores y la
  duración de cada frase.
- **IndexTTS 2.5** (etapa tts): voz más emocional (risas, llantos). Copia la emoción del audio
  original de cada frase (`--emocion`, 0–1, por defecto 0.8). Si una frase no cabe en su hueco, la
  vuelve a generar más rápida de forma natural en vez de estirarla. Antes de pasarle el texto, los
  números, horas, porcentajes, monedas y abreviaturas se escriben con letras («7:30» → «siete y
  treinta», «$25» → «veinticinco dólares», «Sr.» → «señor»), porque IndexTTS no sabe leerlos en español.
- **Acento nativo** (`--muestra-timbre espanol`, opcional): IndexTTS copia el acento de la muestra
  de timbre. Con esta opción, XTTS lee primero un texto en español con la voz clonada de cada personaje
  (`ref_es/H00.wav`…) e IndexTTS clona de ahí. El acento mejora, pero también copia esa lectura neutra
  y se pierden risas y llantos; por eso, por defecto, se clona del actor original.
- **Rubber Band** (etapa mezclar): lo poco que aún haya que acelerar se hace sin sonido metálico.
- **EBU R128** (etapa mezclar): la pista doblada suena igual de fuerte que la original, sin
  comprimir la dinámica; solo limita picos si pasarían de −1 dBTP.

## 7. Aplicar las mejoras a una película ya procesada
Cada etapa guarda su resultado, así que solo se rehace lo necesario:
```bash
# Todo (alineado + diarización exclusiva + traducción + IndexTTS + mezcla nueva). Whisper no se repite.
python doblar.py video.mkv --desde transcribir
# Solo la voz nueva y la mezcla, sin tocar transcripción ni traducción:
python doblar.py video.mkv --desde tts
# Solo la mezcla (Rubber Band + EBU R128) con las voces que ya tenías:
python doblar.py video.mkv --desde mezclar
```
Ojo: `--desde transcribir` repite también la traducción (con Claude, 1–3 USD).
# Solo cambiar la traducción a Hy-MT2 (sin clave de Claude):  --traductor hymt --desde traducir

## 8. Revisar y corregir
- `--hasta traducir` para parar antes de generar voces y revisar `segmentos.json`
  (campo `text_es`) o `subtitulos_es.srt`.
- `voces.json`: un bloque por hablante (`H00` = el que más habla). `referencia` es la muestra que se
  clona (puedes apuntar a otro .wav). Con xtts: `voz_xtts_predefinida` (p. ej. `"Ana Florence"`);
  con edge: `voz_edge`.
- Tras editar: `python doblar.py video.mkv --desde tts` (solo se regeneran las frases cambiadas).
- Si salen demasiados/pocos personajes: `--max-hablantes 8`, `--min-hablantes 4` o `--hablantes N`,
  y vuelve a lanzar con `--desde diarizar`.

## Opciones útiles
| Opción | Efecto |
|---|---|
| `--motor-voz indextts/xtts/edge` | Motor de voz (por defecto IndexTTS 2.5) |
| `--emocion 0.8` | IndexTTS: cuánto copiar la emoción de la frase original (más = más risas y llantos, pero más entonación inglesa) |
| `--muestra-timbre espanol` | IndexTTS: clonar de una muestra en español hecha con XTTS (acento más nativo, menos emoción) |
| `--traductor claude/hymt/google/nllb` | Forzar traductor (por defecto: Claude si hay clave, si no Hy-MT2) |
| `--modelo-hymt tencent/Hy-MT2-1.8B` | Hy-MT2 pequeño, si falta memoria de GPU |
| `--variante es` | Español de España en vez de latino neutro (con Claude o Hy-MT2) |
| `--voz-original 0.15` | Deja el diálogo original muy bajo debajo (estilo voice-over) |
| `--max-velocidad 1.5` | Permite acelerar más las frases largas (en total, IndexTTS + Rubber Band) |
| `--lufs orig/-23/no` | Sonoridad final: igual que el original, un valor fijo o sin ajustar |
| `--estirado atempo` | Volver al estirado antiguo si Rubber Band diera problemas |
| `--sin-alinear` | Usar los tiempos de palabra de Whisper tal cual |
| `--sin-separar` | Si Demucs falla: doblaje sobre el original atenuado |
| `--idioma en` | Fuerza el idioma original |

## Problemas frecuentes
- `cublasLtGetVersion`, `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH` o `libcudnn*.so.9` no encontrado:
  vuelve a ejecutar `bash instalar.sh`. torch usa solo sus propias librerías CUDA, y faster-whisper,
  Hy-MT2 e IndexTTS corren aparte en sus entornos, para que nunca se mezclen. Si sigue fallando, pásame la
  salida de `python doblar.py --diagnostico` y de `pip list | grep -i -E "nvidia|torch|ctranslate"`.
- IndexTTS no instala (`uv sync` falla): pásame el error; mientras, `--motor-voz xtts` sigue funcionando.
- Las voces suenan con algo de acento extranjero: `--muestra-timbre espanol --desde tts` (necesita
  `COQUI_TOS_AGREED=1`); a cambio, menos risas y llantos.
- "Rubber Band no disponible": `apt install rubberband-cli` (o se usa atempo automáticamente).
- Falta memoria de GPU en Whisper: `--modelo-whisper medium`.
- Cada etapa guarda su resultado; si algo se corta, relanza el mismo comando y continúa.
