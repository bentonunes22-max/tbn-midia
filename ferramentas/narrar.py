#!/usr/bin/env python3
"""Locução em português sem ElevenLabs: roda offline e confere o resultado.

Uso: python3 narrar.py falas.txt saida.mp3
falas.txt: uma fala (cena) por linha, números por extenso.
Gera saida.mp3 e saida.json (início e fim de cada fala, para sincronizar as cenas).
Sai com erro (código 1) se o áudio ficar mudo ou se a transcrição não bater.
Requer: pip install --break-system-packages sherpa-onnx==1.13.8 soundfile numpy ; ffmpeg
"""
import difflib, json, re, subprocess, sys, tarfile, unicodedata, urllib.request
from pathlib import Path
import numpy as np, sherpa_onnx, soundfile as sf

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
CACHE = Path.home() / ".cache" / "narrar"
VOZ, VELOCIDADE, PAUSA = 43, 1.05, 0.35
# palavras que a voz erra -> como escrever para ela falar certo
FONETICA = {"TBN": "tê bê ene", "WhatsApp": "uótis épi", "CRECI": "crêci", "IPTU": "i pê tê u",
            "ITBI": "i tê bê i", "FGTS": "éfe gê tê ésse", "Neoville": "Neovíl"}

def baixar(tag, nome):
    pasta = CACHE / nome
    if not pasta.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        arq = CACHE / (nome + ".tar.bz2")
        urllib.request.urlretrieve(BASE + tag + "/" + nome + ".tar.bz2", arq)
        with tarfile.open(arq) as t:
            t.extractall(CACHE, filter="data")
        arq.unlink()
    return str(pasta) + "/"

def norm(s):
    s = unicodedata.normalize("NFD", s.lower())
    return re.sub(r"[^a-z ]", "", "".join(c for c in s if unicodedata.category(c) != "Mn"))

def main(entrada, saida):
    falas = [l.strip() for l in Path(entrada).read_text(encoding="utf-8").splitlines() if l.strip()]
    K = baixar("tts-models", "kokoro-multi-lang-v1_0")
    tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(model=K+"model.onnx", voices=K+"voices.bin",
            tokens=K+"tokens.txt", data_dir=K+"espeak-ng-data", dict_dir=K+"dict",
            lexicon=K+"lexicon-us-en.txt,"+K+"lexicon-zh.txt", lang="pt-br"), num_threads=4)))
    W = baixar("asr-models", "sherpa-onnx-whisper-small")
    asr = sherpa_onnx.OfflineRecognizer.from_whisper(encoder=W+"small-encoder.int8.onnx",
        decoder=W+"small-decoder.int8.onnx", tokens=W+"small-tokens.txt", language="pt", num_threads=4)
    partes, tempos, pos, ruins = [], [], 0.0, []
    for f in falas:
        dito = f
        for a, b in FONETICA.items():
            dito = re.sub(r"\b" + re.escape(a) + r"\b", b, dito)
        g = tts.generate(dito, sid=VOZ, speed=VELOCIDADE)
        a, sr = np.array(g.samples, dtype=np.float32), g.sample_rate
        if not len(a) or np.abs(a).max() < 0.02:
            sys.exit("ERRO: áudio vazio na fala: " + f)
        st = asr.create_stream(); st.accept_waveform(sr, a); asr.decode_stream(st)
        nota = max(difflib.SequenceMatcher(None, norm(x), norm(st.result.text)).ratio() for x in (f, dito))
        print(f"{nota:.2f} | {f} => {st.result.text.strip()}")
        if nota < 0.85: ruins.append(f)
        d = len(a) / sr
        tempos.append({"fala": f, "inicio": round(pos, 2), "fim": round(pos + d, 2)})
        partes += [a, np.zeros(int(PAUSA * sr), dtype=np.float32)]
        pos += d + PAUSA
    wav = str(saida) + ".wav"
    sf.write(wav, np.concatenate(partes), sr)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
                    "-ar", "44100", "-ac", "2", "-b:a", "160k", str(saida)], check=True)
    Path(wav).unlink()
    Path(saida).with_suffix(".json").write_text(json.dumps(tempos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"duração {pos:.1f}s")
    if ruins: sys.exit("ERRO: reescreva estas falas (dicção não conferiu): " + " | ".join(ruins))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
