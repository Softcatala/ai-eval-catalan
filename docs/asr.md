# ASR — Avaluació de models de reconeixement de la parla

L'script `asr/hf-eval.py` mesura la taxa d'error de paraules (WER) i de caràcters (CER) sobre FLEURS i OpenSLR-69 en català. Suporta models Omnilingual ASR, Whisper i Gemma 4 amb entrada d'àudio. El script `asr/cloud-eval.py` avalua models d'API d'OpenAI i Gemini sobre els mateixos benchmarks.

### Instal·lació (ASR)

Requereix [uv](https://docs.astral.sh/uv/).

```bash
cd asr
uv sync
```

Per avaluar models Omnilingual ASR, cal instal·lar també el paquet `omnilingual_asr` a l'entorn d'ASR.

### Execució (ASR)

Executa les ordres `make` des de l'arrel del repositori i les ordres Python des de `asr/`. Pots passar opcions a `make asr-eval` amb `ASR_ARGS`.

**Preparar els benchmarks locals una vegada:**

```bash
make asr-prepare
```

Cada script descarrega 400 mostres de fins a 30 segons i genera els àudios i un `manifest.json` a `benchmarks/fleurs_ca_test_400/` o `benchmarks/openslr69_ca_eval_400/`. Els avaluadors executen tots dos benchmarks per defecte; usa `--benchmark fleurs` o `--benchmark openslr69` per seleccionar-ne un. Per a un conjunt propi, usa `--manifest <ruta/manifest.json>`.

**Llistar els models disponibles:**

```bash
uv run python hf-eval.py --list-models
```

**Avaluar un model local:**

```bash
uv run python hf-eval.py whisper-large-v3 --device cuda --output evals/whisper_large_v3.json
uv run python hf-eval.py whisper-small --output evals/whisper_small.json
uv run python hf-eval.py duhow/whisper-large-v3-turbo-cat --device cuda --output evals/duhow_whisper_large_v3_turbo_cat.json
uv run python hf-eval.py projecte-aina/stt_ca-es_conformer_transducer_large --device cuda --output evals/projecte_aina_stt_ca_es_conformer_transducer_large.json
```

TinyASR només funciona en CPU i requereix Python 3.12 o superior:

```bash
uv run python hf-eval.py softcatala/tinyasr-ca --params-b 0.06 --memory-gb 0.03 --output evals/softcatala_tinyasr_ca.json
```

**Avaluar un model d'API:**

```bash
uv run python cloud-eval.py --list-models
OPENAI_API_KEY="LA_TEVA_CLAU" uv run python cloud-eval.py gpt-transcribe --output evals/gpt_transcribe.json
```

Els models de Gemini requereixen la variable `GEMINI_API_KEY`.

**Executar l'orquestrador per a múltiples models:**

```bash
make asr-eval ASR_ARGS="--device cuda --jobs 2"
```

L'orquestrador omet els models que ja tenen els benchmarks sol·licitats i els models d'API sense la clau corresponent. Usa `--overwrite` per repetir les avaluacions. Els resultats es desen a `asr/evals/`; en executar els avaluadors directament, cal indicar `--output` per desar el JSON.

### Puntuació i majúscules

Els avaluadors desen, en l'avaluació de FLEURS, la proporció de transcripcions que comencen amb majúscula (`capitalized`) i que acaben amb `.`, `?`, `!` o `…` (`punctuated`), abans de normalitzar el text. La taula considera que un model en fa si la proporció és d'almenys el 80 %. No mesura si la puntuació és correcta. Els resultats anteriors a aquest canvi mostren «—» fins que es tornin a avaluar.

### Velocitat (RTF)

La taula i les recomanacions només usen l'RTF d'`asr/benchmark.json`, mesurat per a tots els models a la mateixa màquina (CPU). Cada model transcriu 3 àudios d'escalfament i 50 de FLEURS; l'RTF és el temps total d'inferència dividit per la durada total dels àudios.

Des de l'arrel del repositori, amb l'entorn `asr/.venv` creat:

```bash
make asr-omni-setup                   # una vegada: entorn separat per als models omniASR
make asr-benchmark ASR_ARGS=--check   # comprova que tots els models funcionen
make asr-benchmark                    # mesura els que encara no hi són
```

`asr-omni-setup` crea l'entorn a `~/.cache/asr-omni-venv` (es pot canviar amb `OMNI_VENV`). Usa `ASR_ARGS=--overwrite` per repetir les mesures.

Cada model es carrega amb la seva precisió habitual en CPU (per exemple, Whisper en float32 i Gemma 4 en la precisió desada), i l'RTF ho reflecteix.

[Torna al README](../README.md)
