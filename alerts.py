import io
from PIL import Image
from telegram import Bot
from cv2 import cvtColor, COLOR_BGR2RGB

def send_telegram_image(bot_token, chat_id, image_bgr, caption=""):
    try:
        bot = Bot(token=bot_token)
        rgb = cvtColor(image_bgr, COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        bio = io.BytesIO()
        pil.save(bio, format="JPEG")
        bio.seek(0)
        bot.send_photo(chat_id=chat_id, photo=bio, caption=caption)
    except Exception as e:
        print("Telegram error:", e)
