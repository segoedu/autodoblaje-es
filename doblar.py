#!/usr/bin/env python3
"""
Doblaje automático al español con una voz distinta por hablante.

Pasos (cada uno guarda su resultado en la carpeta de trabajo y se salta si ya existe):
  extraer     -> audio_orig.wav           (ffmpeg)
  separar     -> voz.wav + fondo.wav      (Demucs: diálogo vs. música/efectos)
  transcribir -> transcripcion.json       (faster-whisper + alineado forzado wav2vec2 por palabra)
  diarizar    -> turnos*.json + segmentos_hablantes.json  (pyannote: quién habla cuándo)
  traducir    -> segmentos.json + subtitulos_*.srt        (Claude, Hy-MT2, NLLB o Google)
  voces       -> voces.json + ref/*.wav   (muestra de voz de cada hablante)
  tts         -> tts/*.wav                (IndexTTS 2.5 con emoción y duración, XTTS v2 o edge-tts)
  mezclar     -> audio_es.m4a             (Rubber Band para encajar + volumen EBU R128 como el original)
  mux         -> <video>.ES.mkv           (pista de audio y subtítulos en español añadidos)

Para corregir traducciones o voces: edita segmentos.json / voces.json y vuelve a
ejecutar con  --desde tts  (solo se regeneran las frases que cambiaron).
"""
import argparse
import asyncio
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf

ETAPAS = ["extraer", "separar", "transcribir", "diarizar", "traducir", "voces", "tts", "mezclar", "mux"]
SR = 44100          # frecuencia de trabajo para mezcla
SR_ASR = 16000      # frecuencia para Whisper / pyannote
EXT_AUDIO = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".opus"}

NLLB = {"en": "eng_Latn", "es": "spa_Latn", "fr": "fra_Latn", "de": "deu_Latn", "it": "ita_Latn",
        "pt": "por_Latn", "ru": "rus_Cyrl", "ja": "jpn_Jpan", "ko": "kor_Hang", "zh": "zho_Hans",
        "nl": "nld_Latn", "pl": "pol_Latn", "tr": "tur_Latn", "sv": "swe_Latn", "da": "dan_Latn",
        "no": "nob_Latn", "fi": "fin_Latn", "hi": "hin_Deva", "ar": "arb_Arab", "uk": "ukr_Cyrl"}

EDGE_M = ["es-MX-JorgeNeural", "es-US-AlonsoNeural", "es-ES-AlvaroNeural", "es-CO-GonzaloNeural",
          "es-AR-TomasNeural", "es-CL-LorenzoNeural", "es-VE-SebastianNeural", "es-PE-AlexNeural"]
EDGE_F = ["es-MX-DaliaNeural", "es-US-PalomaNeural", "es-ES-ElviraNeural", "es-CO-SalomeNeural",
          "es-AR-ElenaNeural", "es-CL-CatalinaNeural", "es-VE-PaolaNeural", "es-PE-CamilaNeural"]

FFMPEG = None
ARGS = None
MODELO_CLAUDE = "claude-opus-5-5"


VENV_WHISPER = Path(__file__).resolve().parent / "venv-whisper"
DIR_INDEXTTS = Path(__file__).resolve().parent / "index-tts"     # repo + .venv + checkpoints/
VENV_MT = Path(__file__).resolve().parent / "venv-mt"            # Hy-MT2 (pide transformers >= 5.6)

# Modelos CTC para alinear cada palabra con el audio (los mismos que usa WhisperX).
ALINEADO = {"en": "facebook/wav2vec2-large-960h-lv60-self",
            "es": "jonatasgrosman/wav2vec2-large-xlsr-53-spanish",
            "fr": "jonatasgrosman/wav2vec2-large-xlsr-53-french",
            "de": "jonatasgrosman/wav2vec2-large-xlsr-53-german",
            "it": "jonatasgrosman/wav2vec2-large-xlsr-53-italian",
            "pt": "jonatasgrosman/wav2vec2-large-xlsr-53-portuguese",
            "nl": "jonatasgrosman/wav2vec2-large-xlsr-53-dutch",
            "ru": "jonatasgrosman/wav2vec2-large-xlsr-53-russian",
            "pl": "jonatasgrosman/wav2vec2-large-xlsr-53-polish",
            "ja": "jonatasgrosman/wav2vec2-large-xlsr-53-japanese",
            "zh": "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
            "ar": "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"}


def _libs_de_torch():
    """Carpetas de las librerías CUDA (cuBLAS, cuDNN…) que pide exactamente el torch instalado."""
    import importlib.metadata as md
    from packaging.requirements import Requirement
    dirs = []
    for r in md.requires("torch") or []:
        nombre = Requirement(r).name
        if not nombre.startswith("nvidia-"):
            continue
        try:
            dist = md.distribution(nombre)
        except md.PackageNotFoundError:
            continue
        for f in dist.files or []:
            if ".so" in f.name:
                d = str(Path(dist.locate_file(f)).parent)
                if d not in dirs:
                    dirs.append(d)
    return dirs


def preparar_cuda():
    """Relanza el script con LD_LIBRARY_PATH apuntando SOLO a las librerías CUDA de torch.
    La imagen trae otras (CUDA 12) que, si se cargan antes, mezclan versiones de cuBLAS/cuDNN
    ("cublasLtGetVersion", "CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH").
    faster-whisper, que necesita CUDA 12, corre aparte en su propio entorno (venv-whisper)."""
    if not sys.platform.startswith("linux") or os.environ.get("_DOBLAR_CUDA") == "1":
        return
    try:
        dirs = _libs_de_torch()
    except Exception as e:
        log(f"AVISO: no se pudieron localizar las librerías CUDA de torch ({e})")
        return
    env = dict(os.environ, _DOBLAR_CUDA="1")
    previas = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p and "/nvidia/" not in p]
    env["LD_LIBRARY_PATH"] = ":".join(dirs + previas)
    os.execve(sys.executable, [sys.executable, *sys.argv], env)


def lanzar_whisper(params):
    """Ejecuta faster-whisper en venv-whisper, con sus propias librerías CUDA 12."""
    py = VENV_WHISPER / "bin" / "python"
    if not py.exists():
        raise RuntimeError(f"no existe {VENV_WHISPER}: ejecuta  bash instalar.sh")
    env = _entorno_venv(VENV_WHISPER)
    subprocess.run([str(py), str(Path(__file__).resolve()), "--_whisper", json.dumps(params)],
                   env=env, check=True)


def modo_whisper(params):
    """Se ejecuta DENTRO de venv-whisper (no importa torch)."""
    from faster_whisper import WhisperModel
    if params.get("prueba"):
        m = WhisperModel("tiny", device="cuda", compute_type="float16")
        list(m.transcribe(np.zeros(SR_ASR, np.float32))[0])
        print("faster-whisper en GPU OK")
        return
    log(f"Transcribiendo con Whisper {params['modelo']} en GPU…")
    model = WhisperModel(params["modelo"], device="cuda", compute_type="float16")
    segs_it, info = model.transcribe(params["audio"], language=params["idioma"], beam_size=5,
                                     vad_filter=True, word_timestamps=True,
                                     condition_on_previous_text=False)
    log(f"  idioma: {info.language} ({info.language_probability:.2f}), "
        f"duración {info.duration / 60:.1f} min")
    segs = []
    for s in segs_it:
        txt = s.text.strip()
        if not txt:
            continue
        segs.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": txt,
                     "words": [[round(x.start, 3), round(x.end, 3), x.word] for x in (s.words or [])]})
        if len(segs) % 100 == 0:
            log(f"  {len(segs)} segmentos, {s.end / 60:.1f} / {info.duration / 60:.1f} min")
    guardar_json(params["salida"], {"idioma": info.language, "segmentos": segs})


def _entorno_venv(venv):
    """Variables para lanzar el Python de otro entorno con SUS librerías CUDA."""
    import glob
    libs = sorted(glob.glob(str(venv / "lib" / "python*" / "site-packages" / "nvidia" / "*" / "lib")))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "_DOBLAR_CUDA", "VIRTUAL_ENV")}
    env["LD_LIBRARY_PATH"] = ":".join(libs)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def lanzar_indextts(trabajo):
    """Ejecuta IndexTTS 2.5 en su propio entorno (index-tts/.venv: torch 2.8 + CUDA 12.8)."""
    py = DIR_INDEXTTS / ".venv" / "bin" / "python"
    if not py.exists() or not (DIR_INDEXTTS / "checkpoints" / "config.yaml").exists():
        raise RuntimeError(f"IndexTTS 2.5 no está instalado en {DIR_INDEXTTS}: ejecuta  bash instalar.sh  "
                           "(o usa --motor-voz xtts)")
    env = _entorno_venv(DIR_INDEXTTS / ".venv")
    env["PYTHONPATH"] = str(DIR_INDEXTTS)
    subprocess.run([str(py), str(Path(__file__).resolve()), "--_indextts", str(trabajo)],
                   env=env, cwd=str(DIR_INDEXTTS), check=True)


def _duracion_util(x, sr):
    """Segundos de voz sin el silencio de los extremos (mismo criterio que _recortar)."""
    if not len(x):
        return 0.0
    nz = np.flatnonzero(np.abs(x) > np.abs(x).max() * 0.02)
    return (nz[-1] - nz[0]) / sr if len(nz) else 0.0


def modo_indextts(ruta_trabajo):
    """Se ejecuta DENTRO de index-tts/.venv. Genera cada frase y, si no cabe en su hueco,
    la vuelve a generar más rápida con duration_factor (en vez de estirar el audio después)."""
    if ruta_trabajo == "prueba":
        import torch
        from indextts.infer_v2_5 import IndexTTS2   # noqa: F401
        ok = (DIR_INDEXTTS / "checkpoints" / "config.yaml").exists()
        print(f"IndexTTS 2.5 importa, torch {torch.__version__}, GPU {torch.cuda.is_available()}, "
              f"checkpoints {'OK' if ok else 'FALTAN'}")
        return
    d = leer_json(ruta_trabajo)
    os.chdir(DIR_INDEXTTS)                          # IndexTTS usa ./checkpoints/hf_cache (ruta relativa)
    from indextts.infer_v2_5 import IndexTTS2
    log("Cargando IndexTTS 2.5…")
    tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints",
                    use_bf16=True, use_cuda_kernel=False)
    frases = d["frases"]
    t0, hechas = time.time(), 0
    for k, f in enumerate(frases):
        ruta = Path(f["salida"])
        if ruta.exists():
            continue
        kw = {"spk_audio_prompt": f["ref"], "lang": "ES", "verbose": False}
        if f.get("emo") and d["emo_alpha"] > 0:
            kw.update(emo_audio_prompt=f["emo"], emo_alpha=d["emo_alpha"])
        tmp = ruta.with_name(f"{ruta.stem}.{os.getpid()}.gen.wav")   # único por proceso

        def generar(factor):
            tts.infer(text=f["texto"], output_path=str(tmp), duration_factor=round(factor, 3), **kw)
            x, sr = sf.read(tmp, dtype="float32", always_2d=True)
            tmp.unlink(missing_ok=True)
            return x.mean(1), sr

        limite = 0.12 * len(f["texto"]) + 1.5      # mucho más largo = posible alucinación
        mejor = None
        for _ in range(2):
            x, sr = generar(1.0)
            if mejor is None or len(x) < len(mejor[0]):
                mejor = (x, sr)
            if _duracion_util(x, sr) <= limite:
                break
        x, sr = mejor
        natural = _duracion_util(x, sr)
        if natural > limite:
            log(f"  AVISO: «{f['texto'][:50]}» sale larga ({natural:.1f} s); puede tener pausas o ruidos raros")
        acel = 1.0
        if natural > f["hueco"] * 1.02:            # no cabe: se genera otra vez, más rápida
            pedida = min(natural / f["hueco"], d["max_acel"])
            x2, sr2 = generar(1.0 / pedida)
            # cada generación improvisa de nuevo: si la "rápida" no sale más corta, se queda la primera
            if _duracion_util(x2, sr2) < natural:
                x, sr, acel = x2, sr2, pedida
        with atomico(ruta) as t:
            sf.write(t, x, sr, format="WAV")
        guardar_json(ruta.with_suffix(".json"), {"acel": round(acel, 3), "natural": round(natural, 2),
                                                 "final": round(_duracion_util(x, sr), 2)})
        hechas += 1
        if hechas % 25 == 0:
            eta = (time.time() - t0) / hechas * (len(frases) - k - 1)
            log(f"  {k + 1} / {len(frases)} frases, faltan ~{eta / 60:.0f} min")


def lanzar_hymt(trabajo):
    """Ejecuta Hy-MT2 en venv-mt (transformers 5, que chocaría con coqui-tts en el entorno principal)."""
    py = VENV_MT / "bin" / "python"
    if not py.exists():
        raise RuntimeError(f"no existe {VENV_MT}: ejecuta  bash instalar.sh")
    subprocess.run([str(py), str(Path(__file__).resolve()), "--_hymt", str(trabajo)],
                   env=_entorno_venv(VENV_MT), check=True)


def modo_hymt(ruta_trabajo):
    """Se ejecuta DENTRO de venv-mt. Traduce por lotes y guarda cada lote, para poder reanudar."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if ruta_trabajo == "prueba":
        import transformers
        print(f"transformers {transformers.__version__}, torch {torch.__version__}, "
              f"GPU {torch.cuda.is_available()}")
        return
    d = leer_json(ruta_trabajo)
    salida = Path(d["salida"])
    hechas = leer_json(salida) if salida.exists() else {}
    faltan = [t for t in d["tareas"] if t["clave"] not in hechas]
    if not faltan:
        return
    log(f"Cargando {d['modelo']}…")
    tok = AutoTokenizer.from_pretrained(d["modelo"], trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(d["modelo"], dtype=torch.bfloat16, device_map="cuda",
                                                 trust_remote_code=True).eval()
    faltan.sort(key=lambda t: len(t["prompt"]))
    lote, t0 = 16, time.time()
    for k in range(0, len(faltan), lote):
        grupo = faltan[k:k + lote]
        textos = [tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], tokenize=False,
                                          add_generation_prompt=True) for t in grupo]
        enc = tok(textos, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=256, do_sample=False, repetition_penalty=1.05,
                                 pad_token_id=tok.pad_token_id)
        for t, g in zip(grupo, gen[:, enc["input_ids"].shape[1]:]):
            txt = tok.decode(g, skip_special_tokens=True)
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            hechas[t["clave"]] = txt.split("\n\n")[0].strip().strip('"«»').strip()
        guardar_json(salida, hechas)
        if (k // lote) % 10 == 0:
            n = min(k + lote, len(faltan))
            log(f"  traducidos {n} / {len(faltan)}, faltan ~{(time.time() - t0) / n * (len(faltan) - n) / 60:.0f} min")


def diagnostico():
    """Comprueba que cada pieza funciona en la GPU antes de lanzar un proceso largo."""
    ok = True

    def prueba(nombre, fn):
        nonlocal ok
        try:
            print(f"  [OK]    {nombre}: {fn()}")
        except Exception as e:
            ok = False
            print(f"  [FALLO] {nombre}: {type(e).__name__}: {e}")

    import torch
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}")

    def matmul():
        a = torch.randn(512, 512, device="cuda")
        torch.cuda.synchronize()
        return f"{torch.cuda.get_device_name(0)}, matmul {float((a @ a).sum()):.1f}"

    def conv():   # lo que usa Demucs: ejercita cuDNN
        c = torch.nn.Conv1d(2, 48, 8, 4).cuda()
        y = c(torch.randn(1, 2, 44100, device="cuda"))
        torch.cuda.synchronize()
        return f"conv1d {tuple(y.shape)}"

    prueba("torch + cuBLAS", matmul)
    prueba("torch + cuDNN", conv)
    prueba("faster-whisper (venv-whisper)", lambda: lanzar_whisper({"prueba": True}) or "ver línea anterior")
    prueba("demucs", lambda: __import__("demucs.apply") and "importa")
    prueba("pyannote", lambda: __import__("pyannote.audio").audio.__version__)
    prueba("alineado de palabras (transformers)", lambda: __import__("transformers").__version__)
    prueba("IndexTTS 2.5 (index-tts/.venv)", lambda: lanzar_indextts("prueba") or "ver línea anterior")
    prueba("coqui-tts (XTTS v2: muestras en español y --motor-voz xtts)", lambda: __import__("TTS.api") and "importa")
    prueba("ffmpeg", lambda: subprocess.run([buscar_ffmpeg(), "-version"], capture_output=True,
                                            text=True).stdout.split("\n")[0])
    prueba("Rubber Band (encajar frases)", lambda: _metodo_estirado())
    prueba("HF_TOKEN", lambda: "definido" if os.environ.get("HF_TOKEN") else (_ for _ in ()).throw(
        RuntimeError("no definido (necesario para separar personajes)")))
    prueba("Hy-MT2 (venv-mt)", lambda: lanzar_hymt("prueba") or "ver línea anterior")
    prueba("Claude (traducción)", lambda: "ANTHROPIC_API_KEY definido" if os.environ.get(
        "ANTHROPIC_API_KEY") else "sin clave: se usará Hy-MT2 (gratis, en la GPU)")
    print("Todo listo." if ok else "Hay fallos: revisa LEEME.md → Problemas frecuentes.")
    sys.exit(0 if ok else 1)


# ----------------------------------------------------------------- utilidades
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def buscar_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("No se encontró ffmpeg. Instálalo (apt install ffmpeg) o: pip install imageio-ffmpeg")


def ff(*args):
    subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], check=True)


def ff_pipe(args, entrada=None):
    r = subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", *map(str, args)],
                       input=entrada, stdout=subprocess.PIPE, check=True)
    return r.stdout


@contextmanager
def atomico(p):
    """Escribe en un temporal y solo lo renombra al final si todo fue bien:
    un fallo a medias nunca deja un archivo que parezca terminado."""
    p = Path(p)
    t = p.with_name(p.stem + ".tmp" + p.suffix)
    try:
        yield t
        os.replace(t, p)
    finally:
        if t.exists():
            t.unlink()


def exigir_audio(p, minimo=1.0):
    seg = sf.info(p).frames / sf.info(p).samplerate
    if seg < minimo:
        Path(p).unlink()
        sys.exit(f"{Path(p).name} salió vacío ({seg:.1f}s). Revisa --pista-audio / --inicio.")


def leer_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def guardar_json(p, data):
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def toca(etapa, *salidas):
    """True si hay que ejecutar la etapa (falta alguna salida o se pidió --desde)."""
    if ARGS.desde and ETAPAS.index(etapa) >= ETAPAS.index(ARGS.desde):
        return True
    return not all(Path(s).exists() for s in salidas)


def dispositivo():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    log("AVISO: no hay GPU CUDA disponible, se usará CPU (muy lento).")
    return "cpu"


def liberar_gpu():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def srt_ts(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def escribir_srt(p, segs, campo):
    lineas = []
    n = 0
    for s in segs:
        txt = (s.get(campo) or "").strip()
        if not txt:
            continue
        n += 1
        lineas += [str(n), f"{srt_ts(s['start'])} --> {srt_ts(s['end'])}", txt, ""]
    Path(p).write_text("\n".join(lineas), encoding="utf-8")


def es_video(p):
    return Path(p).suffix.lower() not in EXT_AUDIO


# ----------------------------------------------------------------- 1. extraer
def etapa_extraer(w):
    out = w / "audio_orig.wav"
    if not toca("extraer", out):
        return
    log("Extrayendo audio…")
    corte = []
    if ARGS.inicio:
        corte += ["-ss", ARGS.inicio]
    if ARGS.duracion:
        corte += ["-t", ARGS.duracion]
    with atomico(out) as t:
        ff(*corte, "-i", ARGS.video, "-map", f"0:a:{ARGS.pista_audio}", "-vn",
           "-ac", 2, "-ar", SR, "-c:a", "pcm_f32le", t)
    exigir_audio(out)


# ----------------------------------------------------------------- 2. separar
def etapa_separar(w):
    voz, fondo, orig = w / "voz.wav", w / "fondo.wav", w / "audio_orig.wav"
    if not toca("separar", voz, fondo):
        return
    if ARGS.sin_separar:
        log("Sin separación: el doblaje irá sobre el audio original atenuado (estilo voice-over).")
        with atomico(voz) as tv, atomico(fondo) as tf:
            shutil.copy(orig, tv)
            ff("-i", orig, "-af", "volume=0.25", "-c:a", "pcm_f32le", tf)
        return

    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    dev = dispositivo()
    log(f"Separando diálogo y fondo con Demucs ({ARGS.modelo_demucs})…")
    model = get_model(ARGS.modelo_demucs)
    model.eval()
    iv = model.sources.index("vocals")
    n = sf.info(orig).frames
    bloque, margen = 600 * SR, 5 * SR
    with atomico(voz) as tv, atomico(fondo) as tf, \
            sf.SoundFile(tv, "w", SR, 2, "FLOAT") as fv, sf.SoundFile(tf, "w", SR, 2, "FLOAT") as fb:
        for ini in range(0, n, bloque):
            a0, a1 = max(0, ini - margen), min(n, ini + bloque + margen)
            x, _ = sf.read(orig, start=a0, stop=a1, dtype="float32", always_2d=True)
            mezcla = torch.from_numpy(np.ascontiguousarray(x.T))
            ref = mezcla.mean(0)
            media, desv = ref.mean(), ref.std() + 1e-8
            with torch.no_grad():
                sal = apply_model(model, ((mezcla - media) / desv)[None], device=dev,
                                  split=True, overlap=0.25, progress=False)[0].cpu()
            sal = sal * desv + media
            v = sal[iv]
            f = sal.sum(0) - v
            i0 = ini - a0
            i1 = i0 + min(bloque, n - ini)
            fv.write(v[:, i0:i1].T.numpy())
            fb.write(f[:, i0:i1].T.numpy())
            log(f"  separado {min(ini + bloque, n) / SR / 60:.0f} / {n / SR / 60:.0f} min")
    del model
    liberar_gpu()


# ----------------------------------------------------------------- 3. transcribir
def _ctc_viterbi(em, tokens, blank):
    """Alineado forzado CTC: para cada token, primer y último fotograma en que suena.
    em: log-probabilidades (T, vocab). Devuelve (ini, fin) o None si no cabe."""
    T, J = len(em), len(tokens)
    tok = np.asarray(tokens)
    tr = np.full((T + 1, J + 1), -np.inf, np.float32)
    tr[0, 0] = 0.0
    tr[1:, 0] = np.cumsum(em[:, blank])
    avanza = np.zeros((T, J), bool)
    for t in range(T):
        quedar = tr[t, 1:] + np.maximum(em[t, blank], em[t, tok])   # silencio o el mismo sonido alargado
        pasar = tr[t, :-1] + em[t, tok]
        avanza[t] = pasar > quedar
        tr[t + 1, 1:] = np.where(avanza[t], pasar, quedar)
    if not np.isfinite(tr[T, J]):
        return None
    ini, fin = np.zeros(J, int), np.full(J, -1)
    j = J
    for t in range(T - 1, -1, -1):
        if j == 0:
            break
        if avanza[t, j - 1]:
            ini[j - 1] = t
            fin[j - 1] = max(fin[j - 1], t)
            j -= 1
        elif em[t, tok[j - 1]] >= em[t, blank]:
            fin[j - 1] = max(fin[j - 1], t)
    if j:
        return None
    return ini, np.maximum(fin, ini)


def _alinear(segs, idioma, wav):
    """Corrige el inicio/fin de cada palabra de Whisper (±200 ms) con un modelo wav2vec2.
    Así cada palabra cae en el turno de diarización correcto. Devuelve cuántas se alinearon."""
    modelo = ARGS.modelo_alineado or ALINEADO.get(idioma)
    if not modelo:
        log(f"  sin modelo de alineado para '{idioma}': se usan los tiempos de Whisper "
            "(puedes indicar uno con --modelo-alineado)")
        return 0
    import torch
    from transformers import AutoModelForCTC, AutoProcessor
    dev = dispositivo()
    log(f"Alineando palabras con {modelo}…")
    proc = AutoProcessor.from_pretrained(modelo)
    model = AutoModelForCTC.from_pretrained(modelo).to(dev).eval()
    vocab = proc.tokenizer.get_vocab()
    blank = proc.tokenizer.pad_token_id or 0
    sep = vocab.get("|")
    minusculas = any(len(k) == 1 and k.islower() for k in vocab)
    alineadas = total = 0
    for n_seg, s in enumerate(segs):
        pal = s["words"]
        if not pal:
            continue
        total += len(pal)
        t_a = max(0.0, min(s["start"], pal[0][0]) - 0.3)
        t_b = min(len(wav) / SR_ASR, max(s["end"], pal[-1][1]) + 0.3)
        tokens, tramos = [], []
        for k, (_, _, txt) in enumerate(pal):
            txt = txt.strip().lower() if minusculas else txt.strip().upper()
            ids = [vocab[c] for c in txt if c in vocab and c != "|"]
            if not ids:
                continue
            if tokens and sep is not None:
                tokens.append(sep)
            tramos.append((k, len(tokens), len(tokens) + len(ids) - 1))
            tokens += ids
        x = wav[int(t_a * SR_ASR):int(t_b * SR_ASR)]
        if not tokens or len(x) < SR_ASR // 5:
            continue
        entrada = proc(x, sampling_rate=SR_ASR, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            em = torch.log_softmax(model(entrada).logits[0].float(), -1).cpu().numpy()
        if len(em) < len(tokens):
            continue
        res = _ctc_viterbi(em, tokens, blank)
        if res is None:
            continue
        ini, fin = res
        paso = (t_b - t_a) / len(em)
        for k, i0, i1 in tramos:
            a = round(t_a + ini[i0] * paso, 3)
            b = round(t_a + (fin[i0:i1 + 1].max() + 1) * paso, 3)
            if abs(a - pal[k][0]) < 1.5 and b > a:      # si se va muy lejos, mejor fiarse de Whisper
                pal[k][0], pal[k][1] = a, b
                alineadas += 1
        for k in range(1, len(pal)):                     # tiempos siempre crecientes
            pal[k][0] = max(pal[k][0], pal[k - 1][0])
            pal[k][1] = max(pal[k][1], pal[k][0])
        s["start"], s["end"] = pal[0][0], pal[-1][1]
        if n_seg and n_seg % 200 == 0:
            log(f"  alineados {n_seg} / {len(segs)} segmentos")
    del model
    liberar_gpu()
    log(f"  {alineadas} de {total} palabras alineadas")
    return alineadas


def etapa_transcribir(w):
    out = w / "transcripcion.json"
    crudo = w / "transcripcion_whisper.json"     # salida de Whisper sin alinear (para no repetirla)
    v16 = w / "voz_16k.wav"
    if not toca("transcribir", out):
        return
    exigir_audio(w / "voz.wav")
    if not v16.exists() or v16.stat().st_mtime < (w / "voz.wav").stat().st_mtime:
        with atomico(v16) as t:
            ff("-i", w / "voz.wav", "-ac", 1, "-ar", SR_ASR, "-c:a", "pcm_f32le", t)

    # Reutilizar Whisper si ya se hizo con este mismo voz.wav (p. ej. al relanzar con --desde transcribir
    # solo para alinear). Un transcripcion.json de la versión anterior (sin alinear) también sirve.
    if not crudo.exists() and out.exists() and "alineado" not in leer_json(out):
        os.replace(out, crudo)
    if crudo.exists() and crudo.stat().st_mtime > v16.stat().st_mtime \
            and leer_json(crudo).get("modelo", ARGS.modelo_whisper) == ARGS.modelo_whisper:
        log("Reutilizando la transcripción de Whisper ya hecha.")
    else:
        tmp = w / "transcripcion.tmp.json"
        lanzar_whisper({"modelo": ARGS.modelo_whisper, "idioma": ARGS.idioma,
                        "audio": str(v16), "salida": str(tmp)})
        d = leer_json(tmp)
        if not d["segmentos"]:
            tmp.unlink()
            sys.exit("Whisper no encontró diálogo. Comprueba la pista (--pista-audio) o el fragmento elegido.")
        d["modelo"] = ARGS.modelo_whisper
        guardar_json(crudo, d)
        tmp.unlink()
    d = leer_json(crudo)
    d["alineado"] = False
    if not ARGS.sin_alinear:
        wav, _ = sf.read(v16, dtype="float32")
        try:
            d["alineado"] = _alinear(d["segmentos"], d["idioma"], wav) > 0
        except Exception as e:      # el alineado mejora, pero no es imprescindible
            log(f"  AVISO: el alineado falló ({type(e).__name__}: {e}); se usan los tiempos de Whisper")
            d = leer_json(crudo)
            d["alineado"] = False
            liberar_gpu()
    guardar_json(out, d)
    log(f"  {len(d['segmentos'])} segmentos transcritos")


# ----------------------------------------------------------------- 4. diarizar
def _hablante(t0, t1, ini, fin, etq):
    sol = np.minimum(fin, t1) - np.maximum(ini, t0)
    i = int(sol.argmax())
    if sol[i] > 0:
        return etq[i]
    mid = (t0 + t1) / 2
    return etq[int(np.minimum(np.abs(ini - mid), np.abs(fin - mid)).argmin())]


def _compactar(grupos):
    """Une grupos contiguos del mismo hablante y absorbe fragmentos diminutos."""
    while True:
        g2 = []
        for g in grupos:
            if g2 and g2[-1]["spk"] == g["spk"]:
                g2[-1]["w"] += g["w"]
            else:
                g2.append(g)
        grupos = g2
        if len(grupos) < 2:
            return grupos
        peq = [i for i, g in enumerate(grupos)
               if len(g["w"]) < 2 or g["w"][-1][1] - g["w"][0][0] < 0.6]
        if not peq:
            return grupos
        i = peq[0]
        j = i - 1 if i > 0 else i + 1
        if j < i:
            grupos[j]["w"] = grupos[j]["w"] + grupos[i]["w"]
        else:
            grupos[j]["w"] = grupos[i]["w"] + grupos[j]["w"]
        del grupos[i]


def etapa_diarizar(w):
    out_t, out_s = w / "turnos.json", w / "segmentos_hablantes.json"
    if not toca("diarizar", out_t, out_s):
        return
    trans = leer_json(w / "transcripcion.json")
    segs = trans["segmentos"]

    if ARGS.sin_diarizar:
        turnos = [[s["start"], s["end"], "H00"] for s in segs]
        exclusivos = turnos
    else:
        import torch
        from pyannote.audio import Pipeline
        token = os.environ.get("HF_TOKEN")
        if not token:
            sys.exit("Falta HF_TOKEN (token de Hugging Face). Ver LEEME.md, o usa --sin-diarizar.")
        log(f"Diarizando (quién habla cuándo) con {ARGS.modelo_diarizacion}…")
        try:
            pipe = Pipeline.from_pretrained(ARGS.modelo_diarizacion, token=token)
        except TypeError:  # pyannote 3.x
            pipe = Pipeline.from_pretrained(ARGS.modelo_diarizacion, use_auth_token=token)
        if pipe is None:
            sys.exit("No se pudo cargar el modelo de diarización: acepta sus condiciones en Hugging Face.")
        pipe.to(torch.device(dispositivo()))
        wav, _ = sf.read(w / "voz_16k.wav", dtype="float32")
        kw = {}
        if ARGS.hablantes:
            kw["num_speakers"] = ARGS.hablantes
        if ARGS.min_hablantes:
            kw["min_speakers"] = ARGS.min_hablantes
        if ARGS.max_hablantes:
            kw["max_speakers"] = ARGS.max_hablantes
        onda = torch.from_numpy(np.ascontiguousarray(wav.reshape(1, -1)))   # (canal, tiempo)
        res = pipe({"waveform": onda, "sample_rate": SR_ASR}, **kw)
        ann = getattr(res, "speaker_diarization", res)
        # community-1 da además una versión "exclusiva" (un solo hablante en cada instante), pensada
        # para repartir las palabras de una transcripción. La normal, con solapes, sirve para elegir
        # muestras de voz limpias en la etapa "voces".
        excl = getattr(res, "exclusive_speaker_diarization", None)
        crudo = [[t.start, t.end, spk] for t, _, spk in ann.itertracks(yield_label=True)]
        # renombrar por tiempo total de habla: H00 = quien más habla
        total = {}
        for a, b, s in crudo:
            total[s] = total.get(s, 0) + b - a
        nombre = {s: f"H{i:02d}" for i, s in enumerate(sorted(total, key=total.get, reverse=True))}
        turnos = [[round(a, 3), round(b, 3), nombre[s]] for a, b, s in crudo]
        if excl is not None:
            exclusivos = [[round(t.start, 3), round(t.end, 3), nombre.get(spk, spk)]
                          for t, _, spk in excl.itertracks(yield_label=True)]
            log("  usando la diarización exclusiva para repartir las palabras")
        else:
            exclusivos = turnos
            log("  este modelo no da diarización exclusiva: se usa la normal")
        del pipe
        liberar_gpu()

    turnos.sort()
    exclusivos.sort()
    guardar_json(out_t, turnos)
    guardar_json(w / "turnos_exclusivos.json", exclusivos)
    ini = np.array([t[0] for t in exclusivos])
    fin = np.array([t[1] for t in exclusivos])
    etq = [t[2] for t in exclusivos]

    nuevos = []
    for s in segs:
        palabras = s["words"] or [[s["start"], s["end"], s["text"]]]
        grupos = [{"spk": _hablante(a, b, ini, fin, etq), "w": [[a, b, txt]]} for a, b, txt in palabras]
        for g in _compactar(grupos):
            texto = "".join(x[2] for x in g["w"]).strip()
            if texto:
                nuevos.append({"start": g["w"][0][0], "end": g["w"][-1][1],
                               "speaker": g["spk"], "text": texto})
    for i, s in enumerate(nuevos):
        s["id"] = i
    guardar_json(out_s, {"idioma": trans["idioma"], "segmentos": nuevos})
    hab = sorted({s["speaker"] for s in nuevos})
    log(f"  {len(hab)} hablantes detectados, {len(nuevos)} segmentos")


# ----------------------------------------------------------------- 5. traducir
def _traducir_nllb(textos, idioma):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    src = NLLB.get(idioma)
    if not src:
        sys.exit(f"Idioma '{idioma}' no está en la tabla NLLB del script; usa --traductor google.")
    dev = dispositivo()
    tok = AutoTokenizer.from_pretrained(ARGS.modelo_nllb, src_lang=src)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        ARGS.modelo_nllb, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    bos = tok.convert_tokens_to_ids("spa_Latn")
    orden = sorted(range(len(textos)), key=lambda i: len(textos[i]))
    res = [""] * len(textos)
    for k in range(0, len(orden), 32):
        idx = orden[k:k + 32]
        enc = tok([textos[i] for i in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=256).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, forced_bos_token_id=bos, num_beams=4, max_new_tokens=256)
        for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            res[i] = t.strip()
        if (k // 32) % 10 == 0:
            log(f"  traducidos {min(k + 32, len(orden))} / {len(orden)}")
    del model
    liberar_gpu()
    return res


ESTILO_HYMT = {"latam": "natural spoken neutral Latin American Spanish for film dubbing (use 'ustedes', "
                        "never 'vosotros')",
               "es": "natural spoken Castilian Spanish from Spain for film dubbing (use 'vosotros')"}


def _traducir_hymt(w, segs, idioma):
    """Hy-MT2 (Tencent, gratis, en la GPU). A diferencia de NLLB, ve las frases anteriores como
    contexto y recibe instrucciones de estilo y de longitud (duración disponible de cada frase)."""
    tareas = []
    for i, s in enumerate(segs):
        previas = "\n".join(f"{p['speaker']}: {p['text']}" for p in segs[max(0, i - 6):i])
        dur = s["end"] - s["start"]
        estilo = (f"{ESTILO_HYMT[ARGS.variante]}; concise enough to be spoken naturally in "
                  f"{dur:.1f} seconds (about {max(8, int(dur * 14))} characters at most)")
        prompt = ("[Background Information]\n"
                  f"Film dialogue. The line is spoken by {s['speaker']}. Previous lines:\n{previas or '(none)'}\n\n"
                  "Please translate the following text into Spanish, taking the provided background "
                  "information into consideration. Note that the translation style must strictly conform "
                  f"to [{estilo}]. Note that you should only output the translated result without any "
                  "additional explanation.\n"
                  f"[Source Text]\n{s['text']}")
        clave = hashlib.sha1(f"{ARGS.modelo_hymt}|{prompt}".encode("utf-8")).hexdigest()[:16]
        tareas.append({"clave": clave, "prompt": prompt})
    salida = w / "traduccion_hymt.json"      # resultados parciales: si se corta, continúa
    trabajo = w / "traduccion_hymt.trabajo.json"
    guardar_json(trabajo, {"modelo": ARGS.modelo_hymt, "salida": str(salida.resolve()), "tareas": tareas})
    lanzar_hymt(trabajo.resolve())
    hechas = leer_json(salida)
    res = {}
    for s, t in zip(segs, tareas):
        txt = hechas.get(t["clave"], "")
        if txt and len(txt) <= 4 * len(s["text"]) + 40:      # descarta salidas vacías o desbocadas
            res[s["id"]] = txt
    return res


def _traducir_libre(w, segs, idioma, ids=None):
    """Traductor gratuito: Hy-MT2 si está instalado; lo que falle, con NLLB.
    ids = solo esas frases (las demás sirven de contexto). Devuelve {id: texto}."""
    ids = set(s["id"] for s in segs) if ids is None else set(ids)
    res = {}
    if ARGS.traductor != "nllb" and (VENV_MT / "bin" / "python").exists():
        try:
            res = {k: v for k, v in _traducir_hymt(w, segs, idioma).items() if k in ids}
        except Exception as e:
            log(f"  Hy-MT2 falló ({type(e).__name__}: {e}); se usa NLLB")
    faltan = [s for s in segs if s["id"] in ids and s["id"] not in res]
    if faltan:
        if res:
            log(f"  {len(faltan)} frases sin traducir con Hy-MT2: se hacen con NLLB")
        for s, t in zip(faltan, _traducir_nllb([s["text"] for s in faltan], idioma)):
            res[s["id"]] = t
    return res


def _traducir_google(textos, idioma):
    from deep_translator import GoogleTranslator
    tr = GoogleTranslator(source=idioma or "auto", target="es")
    res = [None] * len(textos)
    fallos_seguidos = 0
    for i, t in enumerate(textos):
        for intento in range(3):
            try:
                res[i] = (tr.translate(t) or "").strip()
                fallos_seguidos = 0
                break
            except Exception as e:
                if intento == 2:
                    fallos_seguidos += 1
                    log(f"  Google falló en #{i}: {str(e)[:80]}")
                time.sleep(2 * (intento + 1))
        if fallos_seguidos >= 3:
            log("  Google está limitando las peticiones; el resto se traduce con NLLB")
            break
        time.sleep(0.25)   # < 5 peticiones/s
        if i % 100 == 0:
            log(f"  traducidos {i} / {len(textos)}")
    return res        # los None los rellena etapa_traducir con el traductor gratuito


VARIANTES = {"latam": "español latinoamericano neutro (como en un doblaje para toda Latinoamérica; "
                      "'ustedes' en vez de 'vosotros')",
             "es": "español de España (como en un doblaje para España; usa 'vosotros')"}


def _traducir_claude(segs, idioma):
    """Traduce con Claude viendo la película entera: mantiene tono, nombres y trato (tú/usted)
    coherentes y ajusta la longitud de cada frase al tiempo disponible para el doblaje."""
    import anthropic
    client = anthropic.Anthropic(max_retries=6)
    guion = "\n".join(f"{s['id']}|{s['speaker']}|{s['end'] - s['start']:.1f}s|{s['text']}" for s in segs)
    sistema = [
        {"type": "text", "text":
            f"Eres un adaptador de doblaje cinematográfico. Traduces del idioma '{idioma}' al "
            f"{VARIANTES[ARGS.variante]}. El texto traducido lo leerá una voz sintética sincronizada "
            "con la imagen, así que:\n"
            "- Cada línea debe poder decirse con naturalidad en su duración (aprox. 14 caracteres por "
            "segundo como máximo). Si hace falta, condensa sin perder el sentido.\n"
            "- Diálogo natural y hablado, no literal. Respeta el registro de cada personaje (los "
            "hablantes H00, H01… son personas distintas) y mantén coherente el trato tú/usted entre ellos.\n"
            "- Nombres propios sin traducir. Escribe los números y siglas como se pronuncian.\n"
            "- Sin acotaciones, sin comillas añadidas, sin notas. Si una línea es solo ruido o "
            "una muletilla sin traducción útil, devuélvela igual o vacía.\n"
            "A continuación está el guion COMPLETO de la película para que tengas el contexto. "
            "Formato de cada línea: id|hablante|duración|texto.\n\n" + guion,
         "cache_control": {"type": "ephemeral"}},
    ]
    esquema = {"type": "object", "additionalProperties": False, "required": ["traducciones"],
               "properties": {"traducciones": {"type": "array", "items": {
                   "type": "object", "additionalProperties": False, "required": ["id", "es"],
                   "properties": {"id": {"type": "integer"}, "es": {"type": "string"}}}}}}
    res = {}
    lote = 80
    for k in range(0, len(segs), lote):
        ids = [s["id"] for s in segs[k:k + lote]]
        pedido = f"Traduce las líneas con id del {ids[0]} al {ids[-1]} (ambos incluidos), una entrada por id."
        try:
            r = client.beta.messages.create(
                model=MODELO_CLAUDE, max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                output_config={"effort": "medium",
                               "format": {"type": "json_schema", "schema": esquema}},
                system=sistema,
                messages=[{"role": "user", "content": pedido}],
            )
            if r.stop_reason in ("refusal", "max_tokens"):
                raise RuntimeError(f"stop_reason={r.stop_reason}")
            texto = next(b.text for b in r.content if b.type == "text")
            for t in json.loads(texto)["traducciones"]:
                if t["id"] in ids:
                    res[t["id"]] = t["es"].strip()
            u = r.usage
            log(f"  traducidos {min(k + lote, len(segs))} / {len(segs)} "
                f"(caché leída {u.cache_read_input_tokens or 0} tokens)")
        except (anthropic.APIStatusError, anthropic.APIConnectionError, RuntimeError,
                ValueError, KeyError, TypeError, StopIteration) as e:
            log(f"  lote {ids[0]}–{ids[-1]} falló con Claude ({e}); se traducirá con Hy-MT2/NLLB")
    return [res.get(s["id"]) for s in segs]      # los None los rellena etapa_traducir


def etapa_traducir(w):
    out = w / "segmentos.json"
    if not toca("traducir", out):
        return
    d = leer_json(w / "segmentos_hablantes.json")
    segs, idioma = d["segmentos"], d["idioma"]
    textos = [s["text"] for s in segs]
    motor = ARGS.traductor
    if motor == "auto":
        motor = "claude" if os.environ.get("ANTHROPIC_API_KEY") else "hymt"
    log(f"Traduciendo {len(textos)} segmentos ({idioma} → es) con {motor}…")
    if motor == "ninguno" or idioma == "es":
        trad = textos
    elif motor == "claude":
        trad = _traducir_claude(segs, idioma)
    elif motor == "google":
        trad = _traducir_google(textos, idioma)
    else:                                   # hymt o nllb
        r = _traducir_libre(w, segs, idioma)
        trad = [r[s["id"]] for s in segs]
    faltan = [s["id"] for s, t in zip(segs, trad) if t is None]
    if faltan:                              # lo que falló con Claude o Google
        r = _traducir_libre(w, segs, idioma, faltan)
        trad = [r[s["id"]] if t is None else t for s, t in zip(segs, trad)]
    for s, t in zip(segs, trad):
        s["text_es"] = t
    guardar_json(out, {"idioma": idioma, "segmentos": segs})
    escribir_srt(w / "subtitulos_orig.srt", segs, "text")
    escribir_srt(w / "subtitulos_es.srt", segs, "text_es")


# ----------------------------------------------------------------- 6. voces
def etapa_voces(w):
    out = w / "voces.json"
    if not toca("voces", out):
        return
    log("Extrayendo una muestra de voz de cada hablante…")
    turnos = leer_json(w / "turnos.json")
    segs = leer_json(w / "segmentos.json")["segmentos"]
    hablantes = sorted({s["speaker"] for s in segs})
    ini = np.array([t[0] for t in turnos])
    fin = np.array([t[1] for t in turnos])
    etq = np.array([t[2] for t in turnos])
    (w / "ref").mkdir(exist_ok=True)
    for viejo in ("tts", "ref_es"):    # las muestras cambian: las frases antiguas ya no valen
        if (w / viejo).exists():
            shutil.rmtree(w / viejo)

    voces, n_m, n_f = {}, 0, 0
    for spk in hablantes:
        mios = etq == spk
        total = float((fin[mios] - ini[mios]).sum())
        limpios = []
        for a, b in zip(ini[mios], fin[mios]):
            if b - a < 1.5:
                continue
            otros = (~mios) & (ini < b) & (fin > a)   # solapa con otro hablante
            if not otros.any():
                limpios.append((a, b))
        limpios.sort(key=lambda t: t[1] - t[0], reverse=True)
        trozos, acum = [], 0.0
        for a, b in limpios:
            b = min(b, a + 10)
            x, _ = sf.read(w / "voz.wav", start=int(a * SR), stop=int(b * SR), dtype="float32", always_2d=True)
            trozos += [x.mean(1), np.zeros(int(0.25 * SR), np.float32)]
            acum += b - a
            if acum >= 15:
                break
        info = {"segundos_habla": round(total, 1), "referencia": None, "f0_hz": None,
                "genero_estimado": "?", "voz_xtts_predefinida": None, "voz_edge": None}
        if acum >= 3:
            ref = np.concatenate(trozos)
            ref = ref / (np.abs(ref).max() + 1e-8) * 0.9
            ruta = w / "ref" / f"{spk}.wav"
            sf.write(ruta, ref, SR)
            info["referencia"] = f"ref/{spk}.wav"
            try:
                import librosa
                y = librosa.resample(ref, orig_sr=SR, target_sr=SR_ASR)
                f0, sonoro, _ = librosa.pyin(y, fmin=65, fmax=400, sr=SR_ASR)
                f0 = f0[sonoro & ~np.isnan(f0)]
                if len(f0):
                    info["f0_hz"] = round(float(np.median(f0)), 1)
                    info["genero_estimado"] = "M" if info["f0_hz"] < 165 else "F"
            except Exception as e:
                log(f"  no se pudo estimar el tono de {spk}: {e}")
        if info["genero_estimado"] == "F":
            info["voz_edge"] = EDGE_F[n_f % len(EDGE_F)]
            n_f += 1
        else:
            info["voz_edge"] = EDGE_M[n_m % len(EDGE_M)]
            n_m += 1
        voces[spk] = info
        log(f"  {spk}: {total / 60:.1f} min de habla, muestra {acum:.0f}s, "
            f"tono {info['f0_hz']} Hz ({info['genero_estimado']}), edge={info['voz_edge']}")
    guardar_json(out, voces)


# ----------------------------------------------------------------- 7. tts
def _limpiar_texto(t):
    t = re.sub(r"[\[\(][^\]\)]*[\]\)]", " ", t)        # [música], (risas)
    t = re.sub(r"[♪♫*#_]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


ABREVIATURAS_ES = {"Sr.": "señor", "Sra.": "señora", "Srta.": "señorita", "Dr.": "doctor", "Dra.": "doctora",
                   "Ud.": "usted", "Uds.": "ustedes", "Vd.": "usted", "Vds.": "ustedes", "etc.": "etcétera",
                   "Mr.": "señor", "Mrs.": "señora", "Ms.": "señorita", "km": "kilómetros",
                   "kg": "kilos", "EE. UU.": "Estados Unidos", "EE.UU.": "Estados Unidos", "nº": "número"}
UNIDADES_ES = {"%": "por ciento", "€": "euros", "$": "dólares", "£": "libras"}
_aviso_num2words = False


def _texto_hablado_es(t):
    """Escribe con letras lo que IndexTTS no sabe leer en español (no trae normalizador para "es"):
    números, horas, porcentajes, monedas, ordinales y abreviaturas. «Llegó el 3 de mayo de 1990 a las
    7:30 con $25» → «Llegó el tres de mayo de mil novecientos noventa a las siete y treinta con
    veinticinco dólares»."""
    global _aviso_num2words
    for a, b in ABREVIATURAS_ES.items():      # en mayúscula si empieza frase
        t = re.sub(rf"(^|[.!?¿¡]\s*)?(?<![\w.]){re.escape(a)}(?!\w)",
                   lambda m: (m[1] or "") + (b.capitalize() if m[1] is not None else b), t)
    if not re.search(r"\d", t):
        return t
    try:
        from num2words import num2words
    except ImportError:
        if not _aviso_num2words:
            log("  AVISO: falta num2words (pip install num2words); los números se pasan a IndexTTS en cifras")
            _aviso_num2words = True
        return t

    def n2w(n, ordinal=False, fem=False):
        try:
            if ordinal:
                p = num2words(int(n), lang="es", to="ordinal")
                return p[:-1] + "a" if fem and p.endswith("o") else p
            return num2words(n, lang="es")
        except Exception:
            return str(n)

    def hora(m):
        h, mi = int(m[1]), int(m[2])
        if h > 24 or mi > 59:
            return m[0]
        h = n2w(h % 12 or 12) if h != 0 else "doce"
        h = "una" if h == "uno" else h
        return f"{h} en punto" if mi == 0 else f"{h} y {n2w(mi)}"

    t = re.sub(r"\b(\d{1,2}):(\d{2})\b", hora, t)
    t = re.sub(r"\b(\d+)\s?([ºª]|\.º|\.ª)", lambda m: n2w(m[1], True, "ª" in m[2]), t)
    # moneda delante ($25 → 25 $) para leerla después del número
    t = re.sub(r"([$€£])\s?(\d+(?:[.,]\d+)*)", r"\2 \1", t)
    # miles con punto o coma (1.000.000 / 1,000) y decimales (3,5 / 3.5 / 1,500.50 / 1.500,50)
    t = re.sub(r"\b(\d{1,3}(?:,\d{3})+)\.(\d+)\b", lambda m: m[1].replace(",", "") + "," + m[2], t)
    t = re.sub(r"\b(\d{1,3}(?:\.\d{3})+),(\d+)\b", lambda m: m[1].replace(".", "") + "," + m[2], t)
    t = re.sub(r"\b\d{1,3}(?:[.,]\d{3})+\b(?![.,]\d)", lambda m: re.sub(r"[.,]", "", m[0]), t)

    def numero(m):
        ent, dec = m[1], m[2]
        txt = n2w(int(ent))
        if dec:
            txt += " coma " + (n2w(int(dec)) if not dec.startswith("0") else " ".join(n2w(int(c)) for c in dec))
        return txt

    t = re.sub(r"\b(\d+)(?:[.,](\d+))?\b", numero, t)
    for s, palabra in UNIDADES_ES.items():
        t = re.sub(rf"\s?{re.escape(s)}", " " + palabra, t)
    # «uno» delante de un nombre: «veintiuno años» → «veintiún años», «uno perro» → «un perro»
    t = re.sub(r"\b(veinti)uno(\s+[a-záéíóúñ])", r"\1ún\2", t)
    t = re.sub(r"\buno(\s+(?!y\b|o\b|de\b|que\b|en\b|a\b)[a-záéíóúñ])", r"un\1", t)
    return re.sub(r"\s+", " ", t).strip()


def _trozos(texto, maximo=200):
    """Divide en frases (y, si hace falta, por comas/espacios) sin pasar de `maximo` caracteres."""
    frases = [f.strip() for f in re.split(r"(?<=[.!?…;:])\s+", texto) if f.strip()]
    trozos = []
    for f in frases:
        while len(f) > maximo:
            corte = max(f.rfind(", ", 0, maximo), f.rfind(" ", 0, maximo))
            corte = corte if corte > maximo // 3 else maximo
            trozos.append(f[:corte].strip(" ,"))
            f = f[corte:].strip(" ,")
        if trozos and len(trozos[-1]) + len(f) + 1 <= maximo:
            trozos[-1] += " " + f
        elif f:
            trozos.append(f)
    return trozos or [texto]


def _huecos(w, segs):
    """Tiempo disponible para cada frase: hasta la siguiente, o su fin original + holgura."""
    total = sf.info(w / "fondo.wav").frames / SR
    orden = sorted(segs, key=lambda s: s["start"])
    res = {}
    for i, s in enumerate(orden):
        siguiente = orden[i + 1]["start"] if i + 1 < len(orden) else total
        res[s["id"]] = max(0.3, min(siguiente - 0.05, s["end"] + ARGS.holgura) - s["start"])
    return res


def _voz(v):
    """Identificador de la voz de un hablante según el motor (forma parte de la caché)."""
    if ARGS.motor_voz == "edge":
        return v.get("voz_edge")
    if ARGS.motor_voz == "indextts":
        return f"{v.get('referencia') or 'frase'}|{ARGS.muestra_timbre}"
    return v.get("voz_xtts_predefinida") or v.get("referencia") or "predef"


def _ruta_tts(w, s, voz, hueco=None):
    clave = f"{ARGS.motor_voz}|{voz}|{s['text_es']}"
    if ARGS.motor_voz == "indextts":    # la duración y la emoción también cambian el audio
        clave += f"|h{hueco:.2f}|v{ARGS.max_velocidad}|e{ARGS.emocion}"
        if _texto_hablado_es(s["text_es"]) != s["text_es"]:
            clave += "|n1"              # números escritos con letras (versión anterior: en cifras)
    ext = "mp3" if ARGS.motor_voz == "edge" else "wav"
    return w / "tts" / f"{s['id']:05d}_{hashlib.sha1(clave.encode('utf-8')).hexdigest()[:10]}.{ext}"


def _tts_edge(pendientes):
    import edge_tts

    async def uno(sem, texto, voz, ruta):
        async with sem:
            for intento in range(5):
                try:
                    tmp = str(ruta) + ".part"
                    await edge_tts.Communicate(texto, voz).save(tmp)
                    os.replace(tmp, ruta)
                    return
                except Exception as e:
                    if intento == 4:
                        log(f"  fallo edge-tts {ruta.name}: {e}")
                    await asyncio.sleep(2 * (intento + 1))

    async def todos():
        sem = asyncio.Semaphore(6)
        await asyncio.gather(*(uno(sem, t, v, r) for t, v, r, _ in pendientes))

    asyncio.run(todos())


def _tts_xtts(w, pendientes, voces):
    if os.environ.get("COQUI_TOS_AGREED") != "1":
        sys.exit("XTTS v2 usa la licencia no comercial CPML (https://coqui.ai/cpml). "
                 "Si la aceptas, ejecuta con COQUI_TOS_AGREED=1, o usa --motor-voz edge.")
    import torch
    from TTS.api import TTS
    dev = dispositivo()
    log("Cargando XTTS v2…")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(dev)
    m = tts.synthesizer.tts_model
    predef = list(getattr(m.speaker_manager, "speakers", {}) or {})
    latentes = {}

    def latente(spk):
        if spk in latentes:
            return latentes[spk]
        v = voces.get(spk, {})
        nombre = v.get("voz_xtts_predefinida")
        if v.get("referencia") and not nombre:
            lat = m.get_conditioning_latents(audio_path=[str(w / v["referencia"])])
        else:
            if not nombre or nombre not in predef:
                nombre = predef[len(latentes) % len(predef)]
            d = m.speaker_manager.speakers[nombre]
            lat = (d["gpt_cond_latent"], d["speaker_embedding"])
        latentes[spk] = lat
        return lat

    t0 = time.time()
    for k, (texto, spk, ruta, _) in enumerate(pendientes):
        gpt, emb = latente(spk)
        partes = []
        for trozo in _trozos(texto):        # XTTS admite ~239 caracteres en español
            mejor = None
            limite = 0.12 * len(trozo) + 1.5   # duración razonable; más = posible alucinación
            for temp in (0.65, 0.75, 0.55):
                with torch.no_grad():
                    wav = np.asarray(m.inference(trozo, "es", gpt, emb, temperature=temp,
                                                 enable_text_splitting=False)["wav"], dtype=np.float32)
                if mejor is None or len(wav) < len(mejor):
                    mejor = wav
                if len(wav) / 24000 <= limite:
                    break
            partes += [mejor, np.zeros(int(0.12 * 24000), np.float32)]
        with atomico(ruta) as t:
            sf.write(t, np.concatenate(partes[:-1]), 24000)
        if k % 25 == 0 and k:
            eta = (time.time() - t0) / k * (len(pendientes) - k)
            log(f"  {k} / {len(pendientes)} frases, faltan ~{eta / 60:.0f} min")
    del tts, m
    liberar_gpu()


TEXTO_MUESTRA_ES = ("Hola. No sé muy bien cómo empezar, pero tengo que contarte algo. Ayer, cuando volvía "
                    "a casa, vi algo que todavía no entiendo. ¿Tú me crees? Porque yo, sinceramente, ya no sé "
                    "qué pensar.")


def _muestras_espanol(w, voces, hablantes):
    """IndexTTS copia el ACENTO de la muestra de timbre. Si la muestra es el actor hablando inglés,
    el español suena a extranjero. Aquí XTTS (acento nativo) dice un texto fijo en español con la voz
    clonada de cada hablante, y esa grabación pasa a ser la muestra de timbre de IndexTTS.
    Devuelve {hablante: ruta}; si XTTS no está disponible, {} (se usan las muestras originales)."""
    carpeta = w / "ref_es"
    carpeta.mkdir(exist_ok=True)
    res, falta = {}, []
    for spk in hablantes:
        if not voces.get(spk, {}).get("referencia"):
            continue
        ruta = carpeta / f"{spk}.wav"
        if ruta.exists():
            res[spk] = ruta
        else:
            falta.append(spk)
    if not falta:
        return res
    if os.environ.get("COQUI_TOS_AGREED") != "1":
        log("  AVISO: para las muestras en español hace falta XTTS (COQUI_TOS_AGREED=1); "
            "se usan las muestras originales en inglés")
        return res
    try:
        import torch
        from TTS.api import TTS
    except ImportError as e:
        log(f"  AVISO: XTTS no disponible ({e}); se usan las muestras originales")
        return res
    log(f"Creando la muestra en español de {len(falta)} hablantes con XTTS (acento nativo)…")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(dispositivo())
    m = tts.synthesizer.tts_model
    for spk in falta:
        gpt, emb = m.get_conditioning_latents(audio_path=[str(w / voces[spk]["referencia"])])
        partes = []
        for trozo in _trozos(TEXTO_MUESTRA_ES):
            with torch.no_grad():
                wav = np.asarray(m.inference(trozo, "es", gpt, emb, temperature=0.65,
                                             enable_text_splitting=False)["wav"], dtype=np.float32)
            partes += [wav, np.zeros(int(0.3 * 24000), np.float32)]
        x = np.concatenate(partes)
        if _duracion_util(x, 24000) < 4:
            log(f"  {spk}: la muestra en español salió demasiado corta; se usa la original")
            continue
        ruta = carpeta / f"{spk}.wav"
        with atomico(ruta) as t:
            sf.write(t, x / (np.abs(x).max() + 1e-8) * 0.9, 24000, format="WAV")
        res[spk] = ruta
    del tts, m
    liberar_gpu()
    return res


def _tts_indextts(w, pendientes, voces, huecos):
    """Prepara las frases y las genera con IndexTTS 2.5 en su entorno aparte.
    Timbre: la muestra del hablante (en español, por defecto). Emoción: el audio original de esa frase."""
    emo_dir = w / "tts" / "emo"
    emo_dir.mkdir(parents=True, exist_ok=True)
    turnos = leer_json(w / "turnos.json")
    ini = np.array([t[0] for t in turnos])
    fin = np.array([t[1] for t in turnos])
    etq = np.array([t[2] for t in turnos])
    muestras = {spk: (w / v["referencia"]).resolve() for spk, v in voces.items() if v.get("referencia")}
    if ARGS.muestra_timbre == "espanol":
        muestras.update({k: r.resolve() for k, r in
                         _muestras_espanol(w, voces, sorted({p[1] for p in pendientes})).items()})
    respaldo = next(iter(muestras.values()), None)
    frases = []
    for texto, spk, ruta, s in pendientes:
        a, b = s["start"], min(s["end"], s["start"] + 15)
        emo = None
        if b - a >= 1.0 and ARGS.emocion > 0:
            # solo si en ese tramo no habla otro personaje más de un tercio del tiempo
            otros = (etq != spk) & (ini < b) & (fin > a)
            pisado = float((np.minimum(fin[otros], b) - np.maximum(ini[otros], a)).sum()) if otros.any() else 0.0
            if pisado < (b - a) / 3:
                emo = emo_dir / f"{s['id']:05d}.wav"
                if not emo.exists():
                    x, _ = sf.read(w / "voz.wav", start=int(a * SR), stop=int(b * SR),
                                   dtype="float32", always_2d=True)
                    x = x.mean(1)
                    sf.write(emo, x / (np.abs(x).max() + 1e-8) * 0.9, SR)
                emo = emo.resolve()                       # el subproceso trabaja en otra carpeta
        ref = muestras.get(spk) or emo
        if not ref and s["end"] - s["start"] >= 0.5:      # sin muestra: mejor su propia frase que otra voz
            ref = emo_dir / f"{s['id']:05d}_timbre.wav"
            if not ref.exists():
                x, _ = sf.read(w / "voz.wav", start=int(a * SR), stop=int(b * SR), dtype="float32", always_2d=True)
                x = x.mean(1)
                sf.write(ref, x / (np.abs(x).max() + 1e-8) * 0.9, SR)
            ref = ref.resolve()
        ref = ref or respaldo
        if not ref:
            log(f"  #{s['id']}: ningún hablante tiene muestra de voz; se omite")
            continue
        frases.append({"texto": _texto_hablado_es(texto), "ref": str(ref), "emo": str(emo) if emo else None,
                       "hueco": round(huecos[s["id"]], 3), "salida": str(ruta.resolve())})
    trabajo = w / "tts" / "trabajo_indextts.json"
    guardar_json(trabajo, {"emo_alpha": ARGS.emocion, "max_acel": ARGS.max_velocidad, "frases": frases})
    lanzar_indextts(trabajo.resolve())


def etapa_tts(w):
    segs = leer_json(w / "segmentos.json")["segmentos"]
    voces = leer_json(w / "voces.json")
    huecos = _huecos(w, segs)
    (w / "tts").mkdir(exist_ok=True)
    pendientes = []
    for s in segs:
        texto = _limpiar_texto(s.get("text_es", ""))
        if not re.search(r"\w", texto):
            continue
        voz = _voz(voces.get(s["speaker"], {}))
        ruta = _ruta_tts(w, s, voz, huecos[s["id"]])
        if not ruta.exists():
            pendientes.append((texto, voz if ARGS.motor_voz == "edge" else s["speaker"], ruta, s))
    if not pendientes:
        log("TTS: todo generado.")
        return
    log(f"Generando {len(pendientes)} frases con {ARGS.motor_voz}…")
    if ARGS.motor_voz == "edge":
        _tts_edge(pendientes)
    elif ARGS.motor_voz == "indextts":
        _tts_indextts(w, pendientes, voces, huecos)
    else:
        _tts_xtts(w, pendientes, voces)


# ----------------------------------------------------------------- 8. mezclar
def _recortar(x):
    if not len(x):
        return x
    nz = np.flatnonzero(np.abs(x) > np.abs(x).max() * 0.02)
    if not len(nz):
        return x[:0]
    return x[max(0, nz[0] - int(0.03 * SR)): nz[-1] + int(0.08 * SR)]


_ESTIRADO = None


def _metodo_estirado():
    """Cómo acelerar una frase sin cambiar el tono: Rubber Band (filtro de ffmpeg o pyrubberband)
    suena más natural que atempo, que queda como último recurso."""
    global _ESTIRADO
    if _ESTIRADO:
        return _ESTIRADO
    exe = FFMPEG or buscar_ffmpeg()
    filtros = subprocess.run([exe, "-hide_banner", "-filters"], capture_output=True, text=True,
                             errors="replace").stdout
    if ARGS and ARGS.estirado == "atempo":
        _ESTIRADO = "atempo"
    elif re.search(r"^\s*\S+\s+rubberband\s", filtros, re.M):
        _ESTIRADO = "rubberband (ffmpeg)"
    else:
        try:
            import pyrubberband  # noqa: F401
            if not shutil.which("rubberband"):
                raise ImportError
            _ESTIRADO = "rubberband (pyrubberband)"
        except ImportError:
            _ESTIRADO = "atempo"
            log("  AVISO: Rubber Band no disponible (apt install rubberband-cli); se usará atempo")
    return _ESTIRADO


def _estirar(x, tempo):
    m = _metodo_estirado()
    if m == "rubberband (pyrubberband)":
        import pyrubberband as pyrb
        return np.asarray(pyrb.time_stretch(x, SR, tempo), np.float32)
    filtro = (f"rubberband=tempo={tempo:.4f}:pitchq=quality:transients=mixed" if m.startswith("rubberband")
              else f"atempo={tempo:.4f}")
    return np.frombuffer(ff_pipe(["-f", "f32le", "-ar", SR, "-ac", 1, "-i", "-",
                                  "-af", filtro, "-f", "f32le", "-"], entrada=x.tobytes()), np.float32).copy()


def _medir_loudness(p):
    """Sonoridad integrada (LUFS) y pico verdadero (dBTP) según EBU R128, con el filtro loudnorm."""
    r = subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-nostats", "-i", str(p), "-af", "loudnorm=print_format=json",
                        "-f", "null", "-"], capture_output=True, text=True, errors="replace")
    d = json.loads(re.findall(r"\{[^{}]*\}", r.stderr)[-1])
    return float(d["input_i"]), float(d["input_tp"])


def etapa_mezclar(w):
    out = w / "audio_es.m4a"
    segs = sorted(leer_json(w / "segmentos.json")["segmentos"], key=lambda s: s["start"])
    voces = leer_json(w / "voces.json")
    huecos = _huecos(w, segs)
    log(f"Ajustando cada frase a su hueco ({_metodo_estirado()}) y mezclando…")
    n = sf.info(w / "fondo.wav").frames
    pista = np.zeros(n, np.float32)
    rampa = np.linspace(0, 1, int(0.01 * SR), dtype=np.float32)
    acelerados = en_tts = 0
    for s in segs:
        if not re.search(r"\w", _limpiar_texto(s.get("text_es", ""))):
            continue
        hueco = huecos[s["id"]]
        ruta = _ruta_tts(w, s, _voz(voces.get(s["speaker"], {})), hueco)
        if not ruta.exists():
            log(f"  falta audio para #{s['id']}, se omite")
            continue
        x = _recortar(np.frombuffer(ff_pipe(["-i", ruta, "-ac", 1, "-ar", SR, "-f", "f32le", "-"]),
                                    np.float32).copy())
        if not len(x):
            continue
        # IndexTTS ya pudo generarla más rápida: entre las dos aceleraciones, nunca más de --max-velocidad
        ya = leer_json(ruta.with_suffix(".json"))["acel"] if ruta.with_suffix(".json").exists() else 1.0
        en_tts += ya > 1.0
        factor = len(x) / SR / hueco
        tope = ARGS.max_velocidad / ya
        if factor > 1.02 and tope > 1.0:
            x = _estirar(x, min(factor, tope))
            acelerados += 1
        # volumen parecido al del diálogo original en ese tramo
        a, b = int(s["start"] * SR), int(s["end"] * SR)
        orig, _ = sf.read(w / "voz.wav", start=a, stop=max(b, a + 1), dtype="float32", always_2d=True)
        rms_o = float(np.sqrt(np.mean(orig.mean(1) ** 2)))
        rms_x = float(np.sqrt(np.mean(x ** 2))) + 1e-8
        x *= np.clip(rms_o / rms_x if rms_o > 1e-3 else 0.1 / rms_x, 0.1, 4.0) * ARGS.ganancia_dialogo
        if len(x) > 2 * len(rampa):
            x[:len(rampa)] *= rampa
            x[-len(rampa):] *= rampa[::-1]
        fin = min(n, a + len(x))
        pista[a:fin] += x[:fin - a]
    if en_tts:
        log(f"  {en_tts} frases generadas ya más rápidas por IndexTTS")
    log(f"  {acelerados} frases estiradas para caber (máx. x{ARGS.max_velocidad} en total)")

    mezcla = w / "mezcla.wav"
    bloque = 60 * SR
    with sf.SoundFile(mezcla, "w", SR, 2, "FLOAT") as fo:     # float: sin recortar, se ajusta abajo
        for a in range(0, n, bloque):
            b = min(n, a + bloque)
            y, _ = sf.read(w / "fondo.wav", start=a, stop=b, dtype="float32", always_2d=True)
            y = y + pista[a:b, None]
            if ARGS.voz_original > 0:
                vo, _ = sf.read(w / "voz.wav", start=a, stop=b, dtype="float32", always_2d=True)
                y += vo * ARGS.voz_original
            fo.write(y)

    # Sonoridad EBU R128: la pista doblada suena igual de fuerte que la original (o al valor de --lufs),
    # con una ganancia fija (no comprime la dinámica) y un limitador solo si algún pico pasaría de -1 dBTP.
    filtro = []
    if ARGS.lufs != "no":
        log("Midiendo sonoridad (EBU R128)…")
        mi, mtp = _medir_loudness(mezcla)
        objetivo = _medir_loudness(w / "audio_orig.wav")[0] if ARGS.lufs == "orig" else float(ARGS.lufs)
        if mi > -70 and objetivo > -70:
            g = objetivo - mi
            filtro.append(f"volume={g:.2f}dB")
            limita = mtp + g > -1.0
            if limita:
                filtro.append("alimiter=limit=0.891:attack=5:release=50:level=0")
            log(f"  {mi:.1f} LUFS → {objetivo:.1f} LUFS ({g:+.1f} dB)"
                + (", con limitador de picos" if limita else ""))
    with atomico(out) as t:
        try:
            ff("-i", mezcla, *(["-af", ",".join(filtro)] if filtro else []), "-c:a", "aac", "-b:a", "192k", t)
        except subprocess.CalledProcessError:
            if not any(f.startswith("alimiter") for f in filtro):
                raise
            filtro[-1] = "alimiter=limit=0.891:attack=5:release=50"      # ffmpeg antiguo sin "level"
            ff("-i", mezcla, "-af", ",".join(filtro), "-c:a", "aac", "-b:a", "192k", t)
    log(f"  audio doblado: {out}")


# ----------------------------------------------------------------- 9. mux
def etapa_mux(w):
    if not es_video(ARGS.video):
        return
    audio, srt = w / "audio_es.m4a", w / "subtitulos_es.srt"
    if ARGS.inicio or ARGS.duracion:
        out = w / "prueba.mp4"
        log("Creando vídeo de prueba (720p) con el audio doblado…")
        corte = (["-ss", ARGS.inicio] if ARGS.inicio else []) + (["-t", ARGS.duracion] if ARGS.duracion else [])
        with atomico(out) as t:
            ff(*corte, "-i", ARGS.video, "-i", audio, "-map", "0:v:0", "-map", "1:a",
               "-vf", "scale=-2:720", "-c:v", "libx264", "-preset", "veryfast", "-crf", 23,
               "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", t)
    else:
        out = Path(ARGS.salida) / f"{Path(ARGS.video).stem}.ES.mkv"
        info = subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-i", ARGS.video],
                              capture_output=True, text=True, errors="replace").stderr
        na = len(re.findall(r"Stream #\d+:\d+.*?: Audio", info))
        ns = len(re.findall(r"Stream #\d+:\d+.*?: Subtitle", info))
        log("Añadiendo pista de audio y subtítulos en español al vídeo (sin recodificar)…")
        with atomico(out) as t:
            ff("-i", ARGS.video, "-i", audio, "-i", srt,
               "-map", "0", "-map", "1:a", "-map", "2:s", "-c", "copy",
               f"-metadata:s:a:{na}", "language=spa", f"-metadata:s:a:{na}", "title=Español (doblaje IA)",
               f"-metadata:s:s:{ns}", "language=spa", f"-metadata:s:s:{ns}", "title=Español (IA)",
               "-disposition:a", 0, f"-disposition:a:{na}", "default", t)
    log(f"  listo: {out}")


# ----------------------------------------------------------------- main
def main():
    global FFMPEG, ARGS
    if len(sys.argv) == 3 and sys.argv[1] == "--_whisper":   # subproceso dentro de venv-whisper
        modo_whisper(json.loads(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--_indextts":  # subproceso dentro de index-tts/.venv
        modo_indextts(sys.argv[2])
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--_hymt":      # subproceso dentro de venv-mt
        modo_hymt(sys.argv[2])
        return
    p = argparse.ArgumentParser(description="Doblaje automático al español con voz distinta por hablante.")
    p.add_argument("video", nargs="?", help="vídeo (mkv/mp4…) o audio de entrada")
    p.add_argument("--diagnostico", action="store_true", help="comprobar GPU y dependencias y salir")
    p.add_argument("--salida", default="salida", help="carpeta de resultados (def. ./salida)")
    p.add_argument("--inicio", help="procesar solo desde este instante (p. ej. 00:10:00) para probar")
    p.add_argument("--duracion", help="procesar solo esta duración (p. ej. 180 o 00:03:00)")
    p.add_argument("--pista-audio", type=int, default=0, help="índice de la pista de audio original (def. 0)")
    p.add_argument("--idioma", help="idioma original (en, fr…); por defecto lo detecta Whisper")
    p.add_argument("--modelo-whisper", default="large-v3")
    p.add_argument("--modelo-alineado", help="modelo wav2vec2 (CTC) para alinear palabras; por defecto según idioma")
    p.add_argument("--sin-alinear", action="store_true", help="usar los tiempos de palabra de Whisper tal cual")
    p.add_argument("--modelo-demucs", default="htdemucs")
    p.add_argument("--modelo-diarizacion", default="pyannote/speaker-diarization-community-1")
    p.add_argument("--hablantes", type=int, help="número exacto de hablantes, si lo sabes")
    p.add_argument("--min-hablantes", type=int)
    p.add_argument("--max-hablantes", type=int)
    p.add_argument("--traductor", choices=["auto", "claude", "hymt", "google", "nllb", "ninguno"], default="auto",
                   help="auto = Claude si hay ANTHROPIC_API_KEY, si no Hy-MT2 (gratis, en la GPU)")
    p.add_argument("--modelo-hymt", default="tencent/Hy-MT2-7B",
                   help="con poca GPU: tencent/Hy-MT2-1.8B")
    p.add_argument("--variante", choices=list(VARIANTES), default="latam", help="español latino o de España")
    p.add_argument("--modelo-nllb", default="facebook/nllb-200-3.3B",
                   help="el 3.3B traduce mejor; con poca GPU usa facebook/nllb-200-distilled-1.3B")
    p.add_argument("--motor-voz", choices=["indextts", "xtts", "edge"], default="indextts",
                   help="indextts = IndexTTS 2.5: clona voz y emoción y ajusta la duración (GPU); "
                        "xtts = XTTS v2 (GPU); edge = voces de Microsoft sin clonar (online)")
    p.add_argument("--emocion", type=float, default=0.8,
                   help="IndexTTS: cuánto copiar la emoción de la frase original (0 = nada, 1 = todo). "
                        "Más alto = más risas/llantos, pero también más entonación del idioma original")
    p.add_argument("--muestra-timbre", choices=["original", "espanol"], default="original",
                   help="IndexTTS: muestra de timbre = el actor original (más parecido y emotivo, algo de acento) "
                        "o su voz clonada leyendo español con XTTS (acento nativo, pero aplana risas y llantos)")
    p.add_argument("--max-velocidad", type=float, default=1.35, help="aceleración máxima para que una frase quepa")
    p.add_argument("--holgura", type=float, default=0.6, help="segundos que una frase puede pasarse de su fin original")
    p.add_argument("--ganancia-dialogo", type=float, default=1.0)
    p.add_argument("--estirado", choices=["rubberband", "atempo"], default="rubberband",
                   help="cómo acelerar las frases que no caben (rubberband suena más natural)")
    p.add_argument("--lufs", default="orig",
                   help="sonoridad final EBU R128: 'orig' = igual que el audio original, un número "
                        "(p. ej. -23) o 'no' para no ajustar")
    p.add_argument("--voz-original", type=float, default=0.0, help="volumen del diálogo original de fondo (0–1)")
    p.add_argument("--sin-separar", action="store_true", help="no usar Demucs (voice-over sobre el original)")
    p.add_argument("--sin-diarizar", action="store_true", help="una sola voz para todos")
    p.add_argument("--desde", choices=ETAPAS, help="rehacer desde esta etapa (las anteriores se reutilizan)")
    p.add_argument("--hasta", choices=ETAPAS, default="mux", help="parar tras esta etapa (p. ej. traducir, para revisar)")
    ARGS = p.parse_args()
    if ARGS.lufs not in ("orig", "no"):
        try:
            float(ARGS.lufs)
        except ValueError:
            p.error("--lufs debe ser 'orig', 'no' o un número como -23")
    preparar_cuda()
    if ARGS.diagnostico:
        diagnostico()
    if not ARGS.video:
        p.error("falta el vídeo de entrada")
    FFMPEG = buscar_ffmpeg()

    nombre = Path(ARGS.video).stem
    if ARGS.inicio or ARGS.duracion:
        nombre += "_prueba_" + re.sub(r"\W", "-", f"{ARGS.inicio or 0}_{ARGS.duracion or 'fin'}")
    w = Path(ARGS.salida) / nombre
    w.mkdir(parents=True, exist_ok=True)
    log(f"Carpeta de trabajo: {w.resolve()}")

    funciones = {"extraer": etapa_extraer, "separar": etapa_separar, "transcribir": etapa_transcribir,
                 "diarizar": etapa_diarizar, "traducir": etapa_traducir, "voces": etapa_voces,
                 "tts": etapa_tts, "mezclar": etapa_mezclar, "mux": etapa_mux}
    for e in ETAPAS[:ETAPAS.index(ARGS.hasta) + 1]:
        funciones[e](w)
    log("Terminado.")


if __name__ == "__main__":
    main()
