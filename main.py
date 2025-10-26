#!/usr/bin/env python3
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
from pynput.keyboard import Controller
import threading, time
import scipy.io.wavfile as wav
import scipy.signal as signal
import logging
import argparse

keyboard = Controller()

# モデルを初期化
model = WhisperModel("turbo", device="cpu", compute_type="int8")

# バッファ用
buffer = []
lock = threading.Lock()

def list_devices():
    logging.info("\n=== 🎧 デバイス一覧 ===")
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        mark = "*" if i == sd.default.device[0] else " "
        logging.info(f"{mark} {i:>2} {d['name']} ({d['max_input_channels']} in)")
    logging.info("======================\n")

def find_device():
    devices = sd.query_devices()
    preferred_names = ["EVO4 アナログサラウンド", "EVO4", "Easy Effects Source"]
    logging.debug(f"preferred_names: {preferred_names}")
    for pref in preferred_names:
        for i, d in enumerate(devices):
            if pref.lower() in d["name"].lower() and d["max_input_channels"] > 0:
                logging.info(f"✅ 使用デバイス: {d['name']} (#{i})")
                return i
    logging.warning("⚠️ Easy Effects/EVO4 が見つからなかったため default を使用")
    return None  # default

def audio_callback(indata, frames, time_info, status):
    if status:
        logging.debug("🔸 status:", status)
    with lock:
        buffer.append(indata.copy())

def transcribe_loop(samplerate):
    previous_texts = set()
    block_list = {"ご視聴ありがとうございました", "最後まで視聴してくれてありがとう", "いらっしゃい！", "ご視聴ありがとうございました。", "ご清聴ありがとうございました", "ありがとうございました", "以上です", "これで終わります", "お疲れ様でした"}
    while True:
        time.sleep(3)
        with lock:
            if not buffer:
                continue
            data = np.concatenate(buffer)
            buffer.clear()
        # 音量を上げる処理
        data = data.astype(np.float32) / 32768.0  # int16 を float32 に変換
        current_volume = np.abs(data).mean()
        if current_volume < 0.1:
            amplification_factor = 100.0  # 音量が低い場合100倍
        else:
            amplification_factor = 10.0  # それ以外10倍
        data = data * amplification_factor
        data = np.clip(data, -1.0, 1.0)  # クリッピングして範囲を-1.0から1.0に
        data = data.flatten()  # 1D arrayに変換
        # Whisper用に16kHzにリサンプル
        data = signal.resample(data, int(len(data) * 16000 / samplerate))
        logging.debug(f"平均音量: {np.abs(data).mean()}")  # デバッグ用音量出力
        # 音声ファイルを保存
        timestamp = int(time.time())
        wav.write(f"audio_{timestamp}.wav", samplerate, (data * 32767).astype(np.int16))
        logging.debug(f"デバッグ: 音声ファイル保存 audio_{timestamp}.wav")
        try:
            logging.debug(f"デバッグ: data shape: {data.shape}, dtype: {data.dtype}, mean: {np.abs(data).mean()}")
            segments, info = model.transcribe(data, beam_size=10, language="ja", vad_filter=False, repetition_penalty=1.0, no_repeat_ngram_size=0, temperature=0.0)
            segments = list(segments)
            logging.debug(f"デバッグ: segments count: {len(segments)}")
            for seg in segments:
                text = seg.text.strip()
                logging.debug(f"デバッグ: segment text: '{text}'")
                if text and text not in previous_texts and text not in block_list:
                    logging.debug(f"デバッグ: 新しいテキスト '{text}' を処理")
                    print(text)
                    previous_texts.add(text)
                    logging.debug(f"デバッグ: previous_texts に追加: {previous_texts}")
                else:
                    logging.debug(f"デバッグ: テキスト '{text}' をスキップ (重複またはブロック)")
        except Exception as e:
            logging.error(f"⚠️ Error: {e}")

def main():
    parser = argparse.ArgumentParser(description='Whisper日本語音声入力')
    subparsers = parser.add_subparsers(dest='command', help='サブコマンド')

    # デフォルト実行
    run_parser = subparsers.add_parser('run', help='音声認識を実行')
    run_parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], help='ログレベル')

    # help
    help_parser = subparsers.add_parser('help', help='ヘルプを表示')

    # version
    version_parser = subparsers.add_parser('version', help='バージョンを表示')

    args = parser.parse_args()

    if args.command == 'help' or args.command is None:
        parser.print_help()
        return
    elif args.command == 'version':
        print("asr version 0.0.1")
        return
    elif args.command == 'run' or not args.command:
        # 実行
        level = getattr(logging, args.log_level.upper()) if hasattr(args, 'log_level') else logging.INFO
        logging.basicConfig(level=level, format='%(levelname)s: %(message)s')
        # faster_whisper のログを抑制
        logging.getLogger('faster_whisper').setLevel(logging.WARNING)

    logging.info("🎙️ Whisper日本語音声入力を開始します。Ctrl+Cで終了。")
    list_devices()
    device_id = find_device()

    # 自動サンプルレート取得
    dev_info = sd.query_devices(device_id, "input")
    samplerate = int(dev_info["default_samplerate"])
    logging.info(f"🎛️ 使用サンプリングレート: {samplerate} Hz\n")

    threading.Thread(target=transcribe_loop, args=(samplerate,), daemon=True).start()

    with sd.InputStream(
        samplerate=samplerate,
        channels=1,
        dtype="int16",
        callback=audio_callback,
        device=device_id,
    ):
        while True:
            sd.sleep(1000)

if __name__ == "__main__":
    main()

