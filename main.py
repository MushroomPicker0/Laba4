import csv
import wave
import os
import json
import re
import pandas as pd
from vosk import Model, KaldiRecognizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from transformers import pipeline

SENTIMENT_MODEL = "cointegrated/rubert-tiny-sentiment-balanced"
sentiment_analyzer = None

def get_sentiment_score(text):
    global sentiment_analyzer
    if sentiment_analyzer is None:
        print("Загрузка модели анализа тональности (это может занять время)...")
        sentiment_analyzer = pipeline("sentiment-analysis", model=SENTIMENT_MODEL, device=-1)

    if not text or len(text.strip()) == 0:
        return 0.0

    try:
        result = sentiment_analyzer(text[:512])[0]
        label = result['label']
        score = result['score']

        if label == 'positive':
            return score
        elif label == 'negative':
            return -score
        else:
            return 0.0
    except Exception:
        return 0.0

def check_audio_format(wav_path):
    try:
        with wave.open(wav_path, 'rb') as wav_file:
            if wav_file.getnchannels() != 1:
                return f"не моно (каналов: {wav_file.getnchannels()})"
            if wav_file.getsampwidth() != 2:
                return f"ширина сэмпла {wav_file.getsampwidth()} байт (нужно 2)"
            if wav_file.getframerate() != 16000:
                return f"частота {wav_file.getframerate()} Гц (нужно 16000)"
            if wav_file.getnframes() == 0:
                return "пустой (0 кадров)"
            return None
    except Exception as e:
        return f"ошибка чтения ({e})"

def recognize_audio(model, wav_path):
    wf = wave.open(wav_path, "rb")
    rec = KaldiRecognizer(model, wf.getframerate())
    
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        rec.AcceptWaveform(data)
    
    final_result = json.loads(rec.FinalResult())
    text = final_result.get("text", "")
    wf.close()
    return text

def normalize_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def read_dataset(dataset_path):
    rows = []
    with open(dataset_path, mode="r", encoding="utf-8-sig", newline='') as f:
        lines = f.readlines()
        for i, line in enumerate(lines):
            line = line.strip()
            if not line or i == 0: continue
            
            if line.startswith('"'): line = line[1:]
            if line.endswith('"'): line = line[:-1]
            
            parts = line.split(',', 6)
            if len(parts) == 7:
                transcript = parts[6]
                if transcript.startswith('""') and transcript.endswith('""'):
                    transcript = transcript[2:-2]
                elif transcript.startswith('"') and transcript.endswith('"'):
                    transcript = transcript[1:-1]
                    
                rows.append({
                    'clip_id': parts[0].strip(),
                    'wav_path': parts[1].strip(),
                    'speaker_id': parts[2].strip(),
                    'card_id': parts[3].strip(),
                    'category': parts[4].strip(),
                    'split': parts[5].strip(),
                    'transcript_manual': transcript.strip()
                })
    return pd.DataFrame(rows)

def run_audit(df, cards_path):
    errors = []
    try:
        cards_df = pd.read_csv(cards_path, encoding="utf-8-sig")
        cards_dict = dict(zip(cards_df['card_id'], zip(cards_df['category'], cards_df['split'])))
    except FileNotFoundError:
        return [f"Файл {cards_path} не найден."]

    if len(df) != 32:
        errors.append(f"В dataset.csv {len(df)} строк вместо 32.")

    clip_ids, wav_paths = set(), set()
    counts, card_splits = {}, {}

    for i, row in df.iterrows():
        clip_id, wav_path = row['clip_id'], row['wav_path']
        speaker_id, card_id = row['speaker_id'], row['card_id']
        category, split = row['category'], row['split']
        transcript = row['transcript_manual']

        if clip_id in clip_ids: errors.append(f"Строка {i+2}: Дубликат clip_id '{clip_id}'")
        clip_ids.add(clip_id)

        if wav_path in wav_paths: errors.append(f"Строка {i+2}: Дубликат wav_path '{wav_path}'")
        wav_paths.add(wav_path)

        if not speaker_id: errors.append(f"Строка {i+2} ({clip_id}): Пустой speaker_id")
        if not transcript: errors.append(f"Строка {i+2} ({clip_id}): Пустой transcript_manual")

        if not os.path.exists(wav_path):
            errors.append(f"Строка {i+2} ({clip_id}): Файл {wav_path} не существует")
        else:
            fmt_err = check_audio_format(wav_path)
            if fmt_err: errors.append(f"Строка {i+2} ({clip_id}): {wav_path} {fmt_err}")

        if card_id not in cards_dict:
            errors.append(f"Строка {i+2} ({clip_id}): card_id '{card_id}' отсутствует в cards.csv")
        else:
            exp_cat, exp_split = cards_dict[card_id]
            if category != exp_cat: errors.append(f"Строка {i+2} ({clip_id}): Категория '{category}' != '{exp_cat}'")
            if split != exp_split: errors.append(f"Строка {i+2} ({clip_id}): Split '{split}' != '{exp_split}'")

        if category and split in ['train', 'test']:
            if category not in counts: counts[category] = {'train': 0, 'test': 0}
            counts[category][split] += 1

        if card_id not in card_splits: card_splits[card_id] = set()
        card_splits[card_id].add(split)

    for card_id, splits in card_splits.items():
        if len(splits) > 1: errors.append(f"Карточка '{card_id}' встречается в обеих частях")

    for category, split_counts in counts.items():
        if split_counts['train'] != 4: errors.append(f"Класс '{category}': {split_counts['train']} в train (нужно 4)")
        if split_counts['test'] != 4: errors.append(f"Класс '{category}': {split_counts['test']} в test (нужно 4)")

    return errors

def create_confusion_matrix(df, true_col, pred_col, output_path):
    categories = ['pickup', 'tracking', 'handover', 'damage']
    matrix = {cat: {c: 0 for c in categories} for cat in categories}
    
    for _, row in df.iterrows():
        true_cat, pred_cat = row[true_col], row[pred_col]
        if true_cat in categories and pred_cat in categories:
            matrix[true_cat][pred_cat] += 1
            
    with open(output_path, mode="w", encoding="utf-8-sig", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['true_category'] + categories)
        for true_cat in categories:
            row_data = [true_cat] + [matrix[true_cat][pred_cat] for pred_cat in categories]
            writer.writerow(row_data)

def main():
    print("="*50)
    print("АУДИТ ДАТАСЕТА")
    print("="*50)
    
    if not os.path.exists("dataset.csv"):
        print("ОШИБКА: dataset.csv не найден!")
        return

    df = read_dataset("dataset.csv")
    errors = run_audit(df, "cards.csv")
    
    if errors:
        print(f"Найдено ошибок: {len(errors)}")
        for err in errors: print(f" - {err}")
        print("\nАудит НЕ пройден. Исправьте ошибки и запустите снова.")
        return
    print("Аудит пройден успешно!")

    print("\n" + "="*50)
    print("РАСПОЗНАВАНИЕ VOSK")
    print("="*50)
    
    model_path = "models/vosk-model-small-ru-0.22"
    if not os.path.exists(model_path):
        print(f"ОШИБКА: Модель не найдена по пути {model_path}.")
        return

    print("Загрузка модели Vosk...")
    model = Model(model_path)
    
    test_df = df[df['split'] == 'test'].copy()
    print(f"Начинаем распознавание {len(test_df)} файлов...")
    
    asr_texts = []
    for i, (_, row) in enumerate(test_df.iterrows(), 1):
        print(f"  [{i}/{len(test_df)}] Распознается: {row['clip_id']}...")
        text = recognize_audio(model, row['wav_path'])
        asr_texts.append(text)
        
    test_df['transcript_asr'] = asr_texts

    print("\n" + "="*50)
    print("ОБУЧЕНИЕ И ПРЕДСКАЗАНИЯ")
    print("="*50)
    
    train_df = df[df['split'] == 'train'].copy()
    train_df['text_norm'] = train_df['transcript_manual'].apply(normalize_text)
    
    test_df['text_manual_norm'] = test_df['transcript_manual'].apply(normalize_text)
    test_df['text_asr_norm'] = test_df['transcript_asr'].apply(normalize_text)
    
    print("Обучение TF-IDF и Логистической регрессии (только на train)...")
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train_df['text_norm'])
    y_train = train_df['category']
    
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train, y_train)
    
    print("Получение предсказаний для 16 тестовых записей...")
    X_test_manual = vectorizer.transform(test_df['text_manual_norm'])
    test_df['pred_manual'] = clf.predict(X_test_manual)
    
    X_test_asr = vectorizer.transform(test_df['text_asr_norm'])
    test_df['pred_asr'] = clf.predict(X_test_asr)
    
    print("\n" + "="*50)
    print("МАТРИЦЫ ОШИБОК И МЕТРИКИ")
    print("="*50)
    
    create_confusion_matrix(test_df, 'category', 'pred_manual', 'confusion_manual.csv')
    create_confusion_matrix(test_df, 'category', 'pred_asr', 'confusion_asr.csv')
    print("Матрицы сохранены в confusion_manual.csv и confusion_asr.csv")
    
    f1_manual = f1_score(test_df['category'], test_df['pred_manual'], average='macro')
    f1_asr = f1_score(test_df['category'], test_df['pred_asr'], average='macro')
    
    print(f"\nMacro-F1 (ручной текст): {f1_manual:.4f}")
    print(f"Macro-F1 (автоматический текст): {f1_asr:.4f}")
    print(f"Разница (ASR - Manual): {f1_asr - f1_manual:.4f}")
    
    changed = (test_df['pred_manual'] != test_df['pred_asr']).sum()
    empty_asr = (test_df['text_asr_norm'] == "").sum()
    
    print(f"Число записей со сменой категории: {changed}")
    print(f"Число пустых автоматических расшифровок: {empty_asr}")

    print("\n" + "="*50)
    print("АНАЛИЗ ТОНАЛЬНОСТИ (SENTIMENT)")
    print("="*50)
    
    print("Анализ тональности ручного текста...")
    test_df['sentiment_manual'] = test_df['transcript_manual'].apply(get_sentiment_score)
    
    print("Анализ тональности ASR текста...")
    test_df['sentiment_asr'] = test_df['transcript_asr'].apply(get_sentiment_score)

    test_df[['clip_id', 'category', 'transcript_manual', 'transcript_asr', 'pred_manual', 'pred_asr', 'sentiment_manual', 'sentiment_asr']].to_csv("predictions.csv", index=False, encoding="utf-8-sig")
    
    print("Анализ тональности завершен! Результаты добавлены в predictions.csv.")
    print("\nГотово! Все файлы сохранены в папке проекта.")

if __name__ == "__main__":
    main()