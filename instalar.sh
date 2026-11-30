#!/usr/bin/env bash
# Instala las dependencias en el servidor con GPU.
# Uso (desde la terminal de JupyterLab):  bash instalar.sh
#
# Cuatro entornos, porque piden versiones distintas de torch/CUDA/transformers:
#   - el Python principal: torch (CUDA de torch), Demucs, pyannote, alineado wav2vec2, XTTS, traducción…
#   - venv-whisper/: solo faster-whisper, con sus propias librerías CUDA 12 + cuDNN 9.
#   - venv-mt/: Hy-MT2 (traducción gratuita), que pide transformers >= 5.6.
#   - index-tts/.venv/: IndexTTS 2.5 (torch 2.8 + CUDA 12.8), creado con uv como pide el proyecto.
set -e
cd "$(dirname "$0")"

apt_instalar() {
  (apt-get update -qq && apt-get install -y -qq "$@") 2>/dev/null \
    || (sudo -n apt-get update -qq && sudo -n apt-get install -y -qq "$@") 2>/dev/null || true
}
echo ">> Programas del sistema: ffmpeg y Rubber Band (acelerar frases sin cambiar el tono)…"
faltan=""
command -v ffmpeg >/dev/null 2>&1 || faltan="$faltan ffmpeg"
command -v rubberband >/dev/null 2>&1 || faltan="$faltan rubberband-cli"
command -v git >/dev/null 2>&1 || faltan="$faltan git"
if [ -n "$faltan" ]; then apt_instalar $faltan; fi

echo ">> Entorno principal…"
python -m pip install -U pip
python -m pip install \
  "pyannote.audio>=4.0" \
  demucs \
  coqui-tts \
  transformers sentencepiece \
  "anthropic>=1.0" deep-translator edge-tts \
  soundfile librosa imageio-ffmpeg packaging spacy pyrubberband num2words
# La imagen trae numexpr/bottleneck compilados para NumPy 1.x; con NumPy 2 avisan al importar.
python -m pip install -U numexpr bottleneck

# Quitar las librerías CUDA 12 que se instalaron antes en el entorno principal (chocan con las de
# torch) y reinstalar EXACTAMENTE las versiones que pide torch.
python - <<'EOF'
import importlib.metadata as md, site, subprocess, sys
from packaging.requirements import Requirement
usuario = site.getusersitepackages()
torch_reqs = [Requirement(r) for r in md.requires("torch") or []]
nombres_torch = {r.name for r in torch_reqs}
for nombre in ("nvidia-cudnn-cu12", "nvidia-cublas-cu12"):
    if nombre in nombres_torch:
        continue
    try:
        d = md.distribution(nombre)
    except md.PackageNotFoundError:
        continue
    if str(d.locate_file("")).startswith(usuario):
        print(f">> Desinstalando {nombre} de {usuario}")
        subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", nombre])
fijadas = [f"{r.name}{r.specifier}" for r in torch_reqs
           if r.name.startswith("nvidia-") and (r.marker is None or r.marker.evaluate({"extra": ""}))]
print(f">> Reinstalando las {len(fijadas)} librerías CUDA de torch")
if fijadas:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", *fijadas])
EOF

echo ">> Entorno aislado para faster-whisper (venv-whisper)…"
[ -x venv-whisper/bin/python ] || python -m venv venv-whisper
# La imagen configura pip con "user = true" (por eso todo va a ~/.local); dentro del venv hay que anularlo.
PIP_USER=0 PYTHONNOUSERSITE=1 venv-whisper/bin/python -m pip install -q -U pip
PIP_USER=0 PYTHONNOUSERSITE=1 venv-whisper/bin/python -m pip install -q \
  faster-whisper soundfile nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"

echo ">> Entorno aislado para la traducción gratuita Hy-MT2 (venv-mt, transformers 5)…"
[ -x venv-mt/bin/python ] || python -m venv venv-mt
PIP_USER=0 PYTHONNOUSERSITE=1 venv-mt/bin/python -m pip install -q -U pip
PIP_USER=0 PYTHONNOUSERSITE=1 venv-mt/bin/python -m pip install -q \
  torch "transformers>=5.6" accelerate numpy soundfile
echo ">> Descargando Hy-MT2-7B (~16 GB)…"
LD_LIBRARY_PATH= PYTHONNOUSERSITE=1 venv-mt/bin/python -c \
  "from huggingface_hub import snapshot_download; snapshot_download('tencent/Hy-MT2-7B')"

echo ">> IndexTTS 2.5 (entorno propio en index-tts/.venv)…"
if [ -d index-tts/.git ]; then
  GIT_LFS_SKIP_SMUDGE=1 git -C index-tts pull -q --ff-only || true
elif [ -d index-tts/.venv ]; then
  echo "   (index-tts/ ya existe sin git: se reutiliza)"
else
  GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/index-tts/index-tts.git index-tts
fi
python -m pip install -q -U uv
(cd index-tts && env -u VIRTUAL_ENV python -m uv sync)
echo ">> Descargando IndexTTS-2.5 y, al cargarlo una vez, sus modelos auxiliares (w2v-bert, BigVGAN…)…"
(cd index-tts && LD_LIBRARY_PATH= PYTHONNOUSERSITE=1 .venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("IndexTeam/IndexTTS-2.5", local_dir="checkpoints")
from indextts.infer_v2_5 import IndexTTS2
IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_bf16=True, use_cuda_kernel=False)
print("IndexTTS 2.5 cargado")
EOF
)

echo ">> Comprobando que todo funciona en la GPU…"
python doblar.py --diagnostico
