# ASR (Automatic Speech Recognition)

Whisper を使用した日本語音声認識ツール。リアルタイムで音声をテキストに変換し、標準出力に表示します。

## 特徴

- Faster Whisper を使用した高速認識
- 日本語対応
- ログレベル選択可能
- CLI コマンド対応

## インストール

```bash
pip install -e .
```

## 使用方法

### 実行

音声入力を開始し、認識されたテキストを標準出力に表示します。Ctrl+C で終了。

```bash
asr run
```

ログレベルを指定して実行:

```bash
asr run --log-level DEBUG  # デバッグ情報も表示
asr run --log-level WARNING  # 警告以上のみ
```

### ヘルプ

使用可能なコマンドとオプションを表示:

```bash
asr help
```

### バージョン

バージョン情報を表示:

```bash
asr version
```

### 例

```bash
$ asr run
🎙️ Whisper日本語音声入力を開始します。Ctrl+Cで終了。
=== 🎧 デバイス一覧 ===
  0 EVO4 アナログサラウンド 4.0 (#16)
✅ 使用デバイス: EVO4 アナログサラウンド 4.0 (#16)
🎛️ 使用サンプリングレート: 48000 Hz

こんにちは
今日もいい天気ですね
```

音声が入力されると、認識された日本語テキストがリアルタイムで出力されます。

## ログレベル

- DEBUG: 詳細なデバッグ情報
- INFO: 基本情報（デフォルト）
- WARNING: 警告のみ
- ERROR: エラーのみ

## 依存関係

- faster-whisper
- numpy
- pynput
- scipy
- sounddevice

## ライセンス

MIT License