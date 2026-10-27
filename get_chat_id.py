import requests
import time

TOKEN = "8578560462:AAH4ZPIM02L7UBxc6QY3PjBNzaKu-kKYlUo"
URL = f"https://api.telegram.org/bot{TOKEN}/getUpdates"

print("--- Telegram Chat ID Finder ---")
print("1. Open your bot in Telegram: @snakedetectoralert_bot")
print("2. Press 'Start' or send a message saying 'Hello'")
print("3. Waiting for your message...")

while True:
    try:
        response = requests.get(URL, timeout=10).json()
        
        if "result" in response and len(response["result"]) > 0:
            last_update = response["result"][-1]
            
            # Extract chat details safely from various update types
            msg_obj = (
                last_update.get("message")
                or last_update.get("channel_post")
                or last_update.get("my_chat_member")
                or {}
            )
            chat_obj = msg_obj.get("chat", {})
            chat_id = chat_obj.get("id")
            user_name = chat_obj.get("first_name") or chat_obj.get("title") or "User"
            
            if chat_id:
                print(f"\n✅ SUCCESS!")
                print(f"User / Chat: {user_name}")
                print(f"YOUR CHAT ID: {chat_id}")
                print("---------------------------------")
                print("Copy this ID and paste it into the Dashboard Settings.")
                break
            
        time.sleep(2)
        
    except Exception as e:
        print(f"Checking updates... ({e})")
        time.sleep(2)
