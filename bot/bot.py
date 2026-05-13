import asyncio
import os
import json
import sys
from datetime import datetime
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), '.env'))

from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import Command
from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton, FSInputFile, BotCommand
from aiogram.client.default import DefaultBotProperties

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(BASE_DIR)

from model.predict import analyze_image_with_cam
from messages import MESSAGES

BOT_TOKEN = os.getenv("BOT_TOKEN")
if not BOT_TOKEN:
    raise ValueError("❌ BOT_TOKEN не найден! Проверьте файл .env в корне проекта.")

bot = Bot(token=BOT_TOKEN, default=DefaultBotProperties(parse_mode="HTML"))
dp = Dispatcher()
user_langs = {}

def get_lang(user_id):
    return user_langs.get(user_id, 'ru')

def save_to_history(user_id, stage, confidence):
    history_dir = os.path.join(BASE_DIR, 'history')
    os.makedirs(history_dir, exist_ok=True)
    file_path = os.path.join(history_dir, f'{user_id}.json')
    history = []
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            history = json.load(f)
    history.append({
        'date': datetime.now().strftime("%Y-%m-%d %H:%M"),
        'stage': stage, 'confidence': confidence
    })
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(history[-10:], f, ensure_ascii=False, indent=4)

async def set_bot_commands(bot: Bot):
    commands = [
        BotCommand(command="start", description="Перезапустить / Тілді таңдау"),
        BotCommand(command="help", description="Инструкция / Нұсқаулық"),
        BotCommand(command="history", description="История / Тарих"),
        BotCommand(command="stop", description="Сброс / Аяқтау")
    ]
    await bot.set_my_commands(commands)

@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    kb = InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="🇷🇺 Русский", callback_data="lang_ru"),
         InlineKeyboardButton(text="🇰🇿 Қазақша", callback_data="lang_kk")]
    ])
    await message.answer(MESSAGES['ru']['start'], reply_markup=kb)

@dp.callback_query(F.data.startswith("lang_"))
async def callback_lang(callback: types.CallbackQuery):
    lang_code = callback.data.split("_")[1]
    user_langs[callback.from_user.id] = lang_code
    await callback.message.edit_text(MESSAGES[lang_code]['lang_changed'])
    await callback.answer()

@dp.message(Command("help"))
async def cmd_help(message: types.Message):
    await message.answer(MESSAGES[get_lang(message.from_user.id)]['help'])

@dp.message(Command("stop"))
async def cmd_stop(message: types.Message):
    if message.from_user.id in user_langs:
        del user_langs[message.from_user.id]
    await message.answer("🔄 Сессия сброшена. Нажмите /start")

@dp.message(Command("history"))
async def cmd_history(message: types.Message):
    user_id = message.from_user.id
    lang = get_lang(user_id)
    file_path = os.path.join(BASE_DIR, 'history', f'{user_id}.json')
    if not os.path.exists(file_path):
        await message.answer(MESSAGES[lang]['history_empty'])
        return
    with open(file_path, 'r', encoding='utf-8') as f:
        history = json.load(f)
    text = MESSAGES[lang]['history_title']
    for idx, item in enumerate(reversed(history), 1):
        text += f"{idx}. {item['date']} - Стадия {item['stage']} ({item['confidence']}%)\n"
    await message.answer(text)

# Обработка и фото, и документов (файлов)
@dp.message(F.photo | F.document)
async def handle_photo(message: types.Message):
    user_id = message.from_user.id
    lang = get_lang(user_id)
    
    if message.document and not message.document.mime_type.startswith('image/'):
        await message.answer("Пожалуйста, отправьте файл изображения (JPG, PNG)." if lang == 'ru' else "Кескін файлын жіберіңіз.")
        return

    msg = await message.answer(MESSAGES[lang]['processing'])
    
    temp_dir = os.path.join(BASE_DIR, 'data', 'temp')
    os.makedirs(temp_dir, exist_ok=True)
    input_path = os.path.join(temp_dir, f"{user_id}_in.jpg")
    output_cam_path = os.path.join(temp_dir, f"{user_id}_out.jpg")
    
    try:
        file_obj = message.photo[-1] if message.photo else message.document
        await bot.download(file_obj, destination=input_path)
        
        stage, confidence = analyze_image_with_cam(input_path, output_cam_path)
        
        if confidence < 70.0:
            await msg.edit_text(MESSAGES[lang]['low_confidence'].format(confidence))
            return
            
        save_to_history(user_id, stage, confidence)
        
        result_text = MESSAGES[lang]['results'][stage]
        file_note = "📂 <i>Анализ оригинала (без сжатия)</i>\n" if message.document else ""
        final_text = f"{result_text}\n\n🤖 <b>AI Уверенность: {confidence}%</b>\n{file_note}\n{MESSAGES[lang]['recommendation']}"
        
        kb = None
        if stage >= 3:
            kb = InlineKeyboardMarkup(inline_keyboard=[
                [InlineKeyboardButton(text=MESSAGES[lang]['btn_doctor'], url="https://t.me/Ophthalmologist_Contact")]
            ])
        
        photo_file = FSInputFile(output_cam_path)
        await message.answer_photo(photo=photo_file, caption=final_text, reply_markup=kb)
        await msg.delete()
        
    except Exception as e:
        await msg.edit_text(f"❌ Ошибка: {e}")
    finally:
        if os.path.exists(input_path): os.remove(input_path)
        if os.path.exists(output_cam_path): os.remove(output_cam_path)

@dp.message(F.text)
async def handle_text(message: types.Message):
    lang = get_lang(message.from_user.id)
    await message.answer("Пожалуйста, отправьте фото глазного дна для анализа." if lang == 'ru' else "Талдау үшін көз түбінің суретін жіберіңіз.")

async def main():
    await set_bot_commands(bot)
    print("🚀 PRO-Бот KözAI запущен и готов к работе!")
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())