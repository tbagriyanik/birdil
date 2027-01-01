"""Inference script: ask a Turkish/English question, get evet/hayır/bilmiyorum.

Supports conversation memory: the model remembers recent Q&A pairs during the
session. Use /reset to clear memory, /help to list commands.
"""

import os
import sys
import warnings
import argparse

from prompt_toolkit import prompt
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory

# Enable ANSI colors on Windows
if os.name == "nt":
    os.system("")

# ANSI color codes
COLOR_RESET = "\033[0m"
COLOR_BOLD = "\033[1m"
COLOR_CYAN = "\033[36m"      # question
COLOR_GREEN = "\033[32m"     # evet/yes
COLOR_RED = "\033[31m"       # hayır/no
COLOR_YELLOW = "\033[33m"    # bilmiyorum/unsure (alternative)
COLOR_ORANGE = "\033[38;5;208m"  # bilmiyorum/unsure (orange)
COLOR_GRAY = "\033[90m"      # meta info
COLOR_MAGENTA = "\033[35m"   # commands/settings

ANSWER_COLORS = {
    0: COLOR_GREEN,   # evet/yes
    1: COLOR_RED,     # hayır/no
    2: COLOR_ORANGE,  # bilmiyorum/unsure (orange)
}

# Varied, human-like responses per label, separated by language
RESPONSE_TEMPLATES = {
    0: {  # evet / yes
        "tr": ["Evet", "Olur", "Tamam", "Doğru", "Kesinlikle", "Tabii ki",
               "Elbette", "Peki", "Tamamdır", "Evet, doğru", "Olabilir"],
        "en": ["Yes", "Sure", "Okay", "Absolutely", "Certainly", "Of course",
               "Definitely", "I agree", "I accept", "Yeah", "Yeah, okay"],
    },
    1: {  # hayır / no
        "tr": ["Hayır", "Yok", "Değil", "Olmaz", "Kesinlikle hayır",
               "Tabii ki değil", "Hayır, yok", "Değil mi?", "Hayır değil",
               "Hayır, teşekkürler"],
        "en": ["No", "Nope", "Not really", "I disagree",
               "I don't think so", "Absolutely not", "Of course not", "No way",
               "Not at all", "No, thank you"],
    },
    2: {  # bilmiyorum / unsure
        "tr": ["Bilmiyorum", "Emin değilim", "Şüpheleniyorum", "Belki",
               "Belki de", "Kesin bilmiyorum", "Fikrim yok", "Bilmiyorum, belki",
               "Eminsem de değilim", "Şüpheliyim", "Biraz emin değilim"],
        "en": ["I don't know", "Not sure", "Maybe", "Perhaps", "I'm not sure",
               "I have no idea", "Unsure", "Could be", "I don't know, maybe",
               "Not really sure", "I am unsure", "I have no clue"],
    },
}

# Track last used index per (label, language) to cycle through varied responses
_last_response_idx = {(0, "tr"): -1, (0, "en"): -1,
                      (1, "tr"): -1, (1, "en"): -1,
                      (2, "tr"): -1, (2, "en"): -1}


def is_turkish(text: str) -> bool:
    """Heuristic: detect Turkish text by Turkish-specific characters."""
    tr_chars = set("çğıöşüÇĞİÖŞÜ")
    return any(ch in tr_chars for ch in text)


def get_varied_response(label_idx: int, text: str = "") -> str:
    """Return a varied human-like response for the predicted label."""
    lang = "tr" if is_turkish(text) else "en"
    options = RESPONSE_TEMPLATES[label_idx][lang]
    key = (label_idx, lang)
    idx = _last_response_idx[key]
    idx = (idx + 1) % len(options)
    _last_response_idx[key] = idx
    return options[idx]


# Arithmetic statements are handled by model.math_solver.solve_math_text, which is
# the single source of truth for the CLI and the web UI. A local duplicate here
# previously drifted out of sync with it, so it has been removed.


class CommandCompleter(Completer):
    """Tab completer for /commands and /settings sub-options."""

    COMMANDS = ["/reset", "/help", "/memory", "/settings", "/set",
                "/status", "/copy"]
    SETTINGS_OPTS = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
    SETTINGS_VAL_1 = ["true", "false", "1", "0", "yes", "no", "evet", "hayır", "on", "off"]
    SETTINGS_VAL_BOOL = SETTINGS_VAL_1
    SETTINGS_VAL_4 = ["tr", "en", "turkish", "english", "türkçe", "ingilizce"]
    SETTINGS_VAL_5 = ["auto", "cpu", "cuda", "gpu"]
    SETTINGS_VAL_6 = SETTINGS_VAL_BOOL
    SETTINGS_VAL_7 = SETTINGS_VAL_BOOL
    SETTINGS_VAL_8 = SETTINGS_VAL_BOOL
    COPY_VALS = ["answer", "cevap", "question", "soru", "both", "ikisi"]
    EXIT_CMDS = ["q", "quit", "çıkış", "exit"]

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/"):
            return

        parts = text.split()
        if len(parts) == 1:
            # Completing the command itself
            prefix = parts[0]
            for cmd in self.COMMANDS:
                if cmd.startswith(prefix):
                    yield Completion(cmd, start_position=-len(prefix))
        elif parts[0] in ("/settings", "/set") and len(parts) == 2:
            # Completing setting number
            prefix = parts[1]
            for opt in self.SETTINGS_OPTS:
                if opt.startswith(prefix):
                    yield Completion(opt, start_position=-len(prefix))
        elif parts[0] in ("/settings", "/set") and len(parts) == 3:
            # Completing setting value
            try:
                idx = int(parts[1])
                values = None
                if idx in (1, 6, 7, 8, 9):
                    values = self.SETTINGS_VAL_BOOL
                elif idx == 4:
                    values = self.SETTINGS_VAL_4
                elif idx == 5:
                    values = self.SETTINGS_VAL_5
                if values is not None:
                    prefix = parts[2]
                    for val in values:
                        if val.startswith(prefix.lower()):
                            yield Completion(val, start_position=-len(prefix))
            except ValueError:
                pass
        elif parts[0] == "/copy" and len(parts) == 2:
            prefix = parts[1]
            for val in self.COPY_VALS:
                if val.startswith(prefix.lower()):
                    yield Completion(val, start_position=-len(prefix))


# Suppress PyTorch nested-tensor prototype warning (harmless, not an error)
warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.clipboard import copy_to_clipboard
from core.context import ConversationContext
from core.memory_store import load_entries, save_entries
from core.pipeline import Predictor
from core.settings import (default_settings, load_settings as load_settings_file,
                           save_settings as save_settings_file)
from core.web_research import web_research
from model.calibration import default_min_confidence
from model.small_lm import load_model, resolve_device
from model.versioning import read_version

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "runs", "small_lm")

SETTINGS_FILE = os.path.join(MODEL_DIR, "settings.json")
HISTORY_FILE = os.path.join(MODEL_DIR, "history.txt")
MEMORY_FILE = os.path.join(MODEL_DIR, "memory.json")

CLI_DEFAULTS = default_settings(
    min_confidence=default_min_confidence(MODEL_DIR))


def load_settings() -> dict:
    """Load settings from disk, or return defaults."""
    return load_settings_file(SETTINGS_FILE, CLI_DEFAULTS)


def save_settings(settings: dict):
    """Persist settings to disk."""
    save_settings_file(SETTINGS_FILE, settings)


def t(settings: dict, tr_text: str, en_text: str) -> str:
    """Translate helper based on current language setting."""
    return tr_text if settings.get("language", "tr") == "tr" else en_text


def lang_display(settings: dict) -> str:
    """Return both languages side by side, the active one first."""
    lang = settings.get("language", "tr")
    return "tr / en" if lang == "tr" else "en / tr"


def _bool_value(text: str):
    """Parse a true/false setting value; returns None when invalid."""
    val = text.lower()
    if val in ("true", "1", "yes", "evet", "on"):
        return True
    if val in ("false", "0", "no", "hayır", "off"):
        return False
    return None


def _copy_message(settings: dict, ok: bool) -> str:
    if ok:
        return t(settings, "Panoya kopyalandı.", "Copied to clipboard.")
    return t(settings, "Pano kullanılamıyor veya kopyalanacak metin yok.",
             "Clipboard unavailable or nothing to copy.")


def _show_web_research(query: str, settings: dict):
    """Print DuckDuckGo results; only called for unsure predictions."""
    results = web_research(query)
    if not results:
        print(f"{COLOR_GRAY}{t(settings, 'Web araştırma sonucu bulunamadı.', 'No web research results found.')}{COLOR_RESET}\n")
        return
    print(f"{COLOR_MAGENTA}{t(settings, 'Web araştırma / Web research:', 'Web araştırma / Web research:')}{COLOR_RESET}")
    for i, item in enumerate(results, 1):
        snippet = item["snippet"]
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        print(f"  {COLOR_CYAN}{i}.{COLOR_RESET} {item['title']}")
        if snippet:
            print(f"     {COLOR_GRAY}{snippet}{COLOR_RESET}")
        if item["url"]:
            print(f"     {COLOR_GRAY}{item['url']}{COLOR_RESET}")
    print()


def main():
    if not os.path.isdir(MODEL_DIR):
        print(f"Model not found at {MODEL_DIR}. Run train.py first.")
        return

    parser = argparse.ArgumentParser(description="Birdil etkileşimli sınıflandırıcı")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "gpu"), default=None,
                        help="Çıkarım cihazı; ayarı geçersiz kılar")
    args = parser.parse_args()

    # Load persisted settings
    settings = load_settings()
    requested_device = args.device or settings.get("device", "auto")
    if requested_device == "gpu":
        requested_device = "cuda"
    try:
        device = resolve_device(requested_device)
    except (ValueError, RuntimeError) as exc:
        print(f"Cihaz ayarı kullanılamadı: {exc}")
        device = resolve_device("cpu")
    model, tokenizer, label_names = load_model(MODEL_DIR, device=str(device))
    print(f"{COLOR_GRAY}Cihaz / Device: {device}{COLOR_RESET}")

    # Conversation memory and pending math state shared with the web UI
    context = ConversationContext(max_memory=settings.get("max_memory", 10))
    if settings.get("persistent_memory"):
        context.restore(load_entries(MEMORY_FILE, "cli"))
    predictor = Predictor(model, tokenizer, device, label_names, context=context)

    # Last prediction kept for /copy and auto-copy.
    last_question = ""
    last_answer = ""

    _exit_tr = "Çıkış yapmak için q veya quit yazın."
    _exit_en = "Type 'q' or 'quit' to exit."
    print(f"{COLOR_MAGENTA}{t(settings, _exit_tr, _exit_en)}{COLOR_RESET}\n")
    print(f"{COLOR_MAGENTA}{t(settings, 'Komutlar / Commands:', 'Komutlar / Commands:')}{COLOR_RESET}")
    print(f"  {COLOR_BOLD}/reset{COLOR_RESET}    - {t(settings, 'Hafızayı temizle', 'Clear memory')}")
    print(f"  {COLOR_BOLD}/help{COLOR_RESET}     - {t(settings, 'Bu yardım menüsünü göster', 'Show this help')}")
    print(f"  {COLOR_BOLD}/memory{COLOR_RESET}   - {t(settings, 'Son konuşmaları göster', 'Show recent memory')}")
    print(f"  {COLOR_BOLD}/settings{COLOR_RESET} - {t(settings, 'Ayarları göster ve değiştir', 'Show and change settings')}\n")
    print(f"  {COLOR_BOLD}/status{COLOR_RESET}   - {t(settings, 'Model ve cihaz durumunu göster', 'Show model and device status')}\n")
    print(f"  {COLOR_BOLD}/copy{COLOR_RESET}     - {t(settings, 'Son cevabı/soruyu panoya kopyala (/copy answer|question|both)', 'Copy last answer/question (/copy answer|question|both)')}\n")
    print(f"{COLOR_MAGENTA}{t(settings, 'Örnek sorular / Example questions:', 'Örnek sorular / Example questions:')}{COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} Hava güzel mi?          {COLOR_GREEN}(evet/yes){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} Kapı açık mı?           {COLOR_GREEN}(evet/yes){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} 2-3 = -2 midir?         {COLOR_RED}(hayır/no){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} Telefonun yok mu?       {COLOR_RED}(hayır/no){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} Hava nasıl?             {COLOR_ORANGE}(bilmiyorum/unsure){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} Ne yapıyorsun?          {COLOR_ORANGE}(bilmiyorum/unsure){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} Is 2+3 = 5?            {COLOR_GREEN}(evet/yes){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} Is 2+2 = 5?            {COLOR_RED}(hayır/no){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} What is the meaning     {COLOR_ORANGE}(bilmiyorum/unsure){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} of life?{COLOR_RESET}")
    print(f"{COLOR_MAGENTA}{t(settings, 'Hesap örnekleri / Math examples:', 'Hesap örnekleri / Math examples:')}{COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} 2+2 = 4 midir?          {COLOR_GREEN}(evet/yes){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} 2x + 3 = 7              {COLOR_YELLOW}(x = 2){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} x^2 - 5x + 6 = 0        {COLOR_YELLOW}(x₁=2, x₂=3){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} 3/4 + 1/2 kaç?          {COLOR_YELLOW}(5/4){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} 150'nin yüzde 20'si?    {COLOR_YELLOW}(30){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} 2 km kaç metre?         {COLOR_YELLOW}(2000){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} yarıçapı 5 dairenin     {COLOR_YELLOW}(≈78.54){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} alanı?{COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} 12 volt 4 ohm akım?      {COLOR_YELLOW}(3 A){COLOR_RESET}")
    print(f"  {COLOR_CYAN}-{COLOR_RESET} What is 20 percent of 150? {COLOR_YELLOW}(30){COLOR_RESET}\n")

    while True:
        try:
            try:
                text = prompt(
                    t(settings, "Soru / Question: ", "Question / Soru: "),
                    completer=CommandCompleter(),
                    history=FileHistory(HISTORY_FILE),
                ).strip()
            except Exception:
                # Fallback for environments without a real console (e.g. piped input)
                text = input(t(settings, "Soru / Question: ", "Question / Soru: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{COLOR_MAGENTA}{t(settings, 'Görüşmek üzere! Bye!', 'Goodbye! Bye!')}{COLOR_RESET}")
            break

        cmd = text.lower()
        if cmd in ("q", "quit", "çıkış", "exit"):
            print("Görüşmek üzere! Bye!")
            break
        if not text:
            continue
        if cmd in ("/reset",):
            context.clear()
            if settings.get("persistent_memory"):
                save_entries(MEMORY_FILE, "cli", [])
            print(f"{COLOR_GREEN}{t(settings, 'Hafıza temizlendi.', 'Memory cleared.')}{COLOR_RESET}")
            continue
        if cmd in ("/help",):
            print(f"{COLOR_MAGENTA}{t(settings, 'Komutlar / Commands:', 'Komutlar / Commands:')}{COLOR_RESET}")
            print(f"  {COLOR_BOLD}/reset{COLOR_RESET}    - {t(settings, 'Hafızayı temizle', 'Clear memory')}")
            print(f"  {COLOR_BOLD}/help{COLOR_RESET}     - {t(settings, 'Bu yardım menüsünü göster', 'Show this help')}")
            print(f"  {COLOR_BOLD}/memory{COLOR_RESET}   - {t(settings, 'Son konuşmaları göster', 'Show recent memory')}")
            print(f"  {COLOR_BOLD}/settings{COLOR_RESET} - {t(settings, 'Ayarları göster ve değiştir', 'Show and change settings')} ({COLOR_BOLD}/set{COLOR_RESET})")
            print(f"  {COLOR_BOLD}/copy{COLOR_RESET}     - {t(settings, 'Panoya kopyala: /copy answer|question|both', 'Copy to clipboard: /copy answer|question|both')}")
            print(f"  {COLOR_BOLD}/status{COLOR_RESET}   - {t(settings, 'Model ve cihaz durumu', 'Model and device status')}")
            continue
        if cmd in ("/status",):
            version = read_version(MODEL_DIR).get("version", "")
            print(f"{COLOR_GRAY}Birdil status:{COLOR_RESET}")
            print(f"  {t(settings, 'Cihaz', 'Device')}: {device}  |  {t(settings, 'Sürüm', 'Version')}: {version or '-'}  |  {t(settings, 'Hafıza', 'Memory')}: {context.memory_size}/{context.memory_limit}  |  {t(settings, 'Max len', 'Max len')}: {tokenizer.max_len}")
            continue

        if cmd in ("/memory",):
            if not context.memory:
                print(f"{COLOR_YELLOW}{t(settings, 'Hafıza boş.', 'Memory is empty.')}{COLOR_RESET}")
            else:
                for i, entry in enumerate(context.memory, 1):
                    q, a, c = entry["question"], entry["label"], entry["confidence"]
                    # Map answer label back to color index
                    label_color_idx = {"evet/yes": 0, "hayır/no": 1, "bilmiyorum/unsure": 2}.get(a, 0)
                    ac = ANSWER_COLORS.get(label_color_idx, COLOR_RESET)
                    varied = get_varied_response(label_color_idx, q)
                    print(f"  {COLOR_CYAN}{i}.{COLOR_RESET} {q}  ->  {ac}{varied}{COLOR_RESET}  [{a}  {c:.2f}]")
            continue
        if cmd in ("/settings", "/set"):
            print(f"{COLOR_MAGENTA}{t(settings, 'Ayarlar / Settings:', 'Ayarlar / Settings:')}{COLOR_RESET}")
            print(f"  {COLOR_BOLD}1.{COLOR_RESET} {t(settings, 'Dağılımı göster', 'Show distribution')}: {settings['show_distribution']}")
            print(f"  {COLOR_BOLD}2.{COLOR_RESET} {t(settings, 'Minimum güven', 'Min confidence')}: {settings['min_confidence']}")
            print(f"  {COLOR_BOLD}3.{COLOR_RESET} {t(settings, 'Hafıza boyutu', 'Memory size')}: {settings['max_memory']}")
            print(f"  {COLOR_BOLD}4.{COLOR_RESET} {t(settings, 'Language', 'Language / Dil')}: {lang_display(settings)}")
            print(f"  {COLOR_BOLD}5.{COLOR_RESET} {t(settings, 'Cihaz', 'Device')}: {settings.get('device', 'auto')}")
            print(f"  {COLOR_BOLD}6.{COLOR_RESET} {t(settings, 'AI tahminini zorla', 'Force AI prediction')}: {settings.get('force_prediction', False)}")
            print(f"  {COLOR_BOLD}7.{COLOR_RESET} {t(settings, 'Web araştırma', 'Web research')}: {settings.get('web_research', False)}")
            print(f"  {COLOR_BOLD}8.{COLOR_RESET} {t(settings, 'Otomatik kopyala', 'Auto-copy')}: {settings.get('auto_copy', False)}")
            print(f"  {COLOR_BOLD}9.{COLOR_RESET} {t(settings, 'Kalıcı hafıza', 'Persistent memory')}: {settings.get('persistent_memory', False)}")
            print(f"{COLOR_GRAY}{t(settings, '/settings <no> <değer>  (örn: /settings 2 0.5)', '/settings <no> <value>  (e.g. /settings 2 0.5)')}{COLOR_RESET}")
            continue

        # /copy [answer|cevap|question|soru|both|ikisi]
        parts = text.split()
        if parts[0].lower() == "/copy":
            which = parts[1].lower() if len(parts) > 1 else "answer"
            if which in ("answer", "cevap"):
                payload = last_answer
            elif which in ("question", "soru"):
                payload = last_question
            elif which in ("both", "ikisi"):
                payload = (f"{t(settings, 'Soru', 'Question')}: {last_question}\n"
                           f"{t(settings, 'Cevap', 'Answer')}: {last_answer}")
            else:
                print(f"{COLOR_MAGENTA}{t(settings, 'Kullanım: /copy answer|question|both', 'Usage: /copy answer|question|both')}{COLOR_RESET}")
                continue
            if copy_to_clipboard(payload):
                print(f"{COLOR_GREEN}{_copy_message(settings, True)}{COLOR_RESET}")
            else:
                print(f"{COLOR_YELLOW}{_copy_message(settings, False)}{COLOR_RESET}")
            continue

        # /settings <no> <value>
        parts = text.split()
        if parts[0].lower() in ("/settings", "/set") and len(parts) == 3:
            try:
                idx = int(parts[1])
                if idx == 1:
                    val = parts[2].lower() in ("true", "1", "yes", "evet", "on")
                    settings["show_distribution"] = val
                    save_settings(settings)
                    print(f"{t(settings, 'Dağılımı göster', 'Show distribution')}: {val}")
                elif idx == 2:
                    val = float(parts[2])
                    if not 0 <= val <= 1:
                        print(f"{t(settings, 'Güven 0 ile 1 arasında olmalı.', 'Confidence must be between 0 and 1.')}")
                    else:
                        settings["min_confidence"] = val
                        save_settings(settings)
                        print(f"{t(settings, 'Minimum güven', 'Min confidence')}: {val}")
                elif idx == 3:
                    val = int(parts[2])
                    if val < 1:
                        print(f"{t(settings, 'Hafıza boyutu en az 1 olmalı.', 'Memory size must be at least 1.')}")
                    else:
                        settings["max_memory"] = val
                        context.resize(val)
                        save_settings(settings)
                        print(f"{t(settings, 'Hafıza boyutu', 'Memory size')}: {val}")
                elif idx == 4:
                    val = parts[2].lower()
                    if val in ("tr", "en", "turkish", "english", "ingilizce", "türkçe"):
                        norm = "tr" if val in ("tr", "turkish", "türkçe") else "en"
                        settings["language"] = norm
                        save_settings(settings)
                        print(f"{t(settings, 'Language', 'Language / Dil')}: {lang_display(settings)}")
                    else:
                        print(f"{t(settings, 'Geçersiz dil. Kullan: tr veya en', 'Invalid language. Use tr or en')}")
                elif idx == 5:
                    val = parts[2].lower()
                    if val not in ("auto", "cpu", "cuda", "gpu"):
                        print(f"{t(settings, 'Cihaz auto, cpu, gpu veya cuda olmalı.', 'Device must be auto, cpu, gpu or cuda.')}")
                    else:
                        try:
                            normalized_device = "cuda" if val == "gpu" else val
                            new_device = resolve_device(normalized_device)
                            settings["device"] = normalized_device
                            save_settings(settings)
                            print(f"{t(settings, 'Cihaz değişikliği için uygulamayı yeniden başlatın.', 'Restart the app to apply the device change.')} ({new_device})")
                        except RuntimeError as exc:
                            print(f"{exc}")
                elif idx in (6, 7, 8, 9):
                    val = _bool_value(parts[2])
                    if val is None:
                        print(f"{t(settings, 'Değer true veya false olmalı.', 'Value must be true or false.')}")
                        continue
                    if idx == 6:
                        settings["force_prediction"] = val
                        label = t(settings, 'Zorunlu AI tahmini', 'Forced AI prediction')
                    elif idx == 7:
                        settings["web_research"] = val
                        label = t(settings, 'Web araştırma', 'Web research')
                    elif idx == 8:
                        settings["auto_copy"] = val
                        label = t(settings, 'Cevabı otomatik kopyala', 'Auto-copy answer')
                    else:
                        settings["persistent_memory"] = val
                        label = t(settings, 'Kalıcı hafıza', 'Persistent memory')
                        if val:
                            context.restore(load_entries(MEMORY_FILE, "cli"))
                    save_settings(settings)
                    print(f"{label}: {val}")
                else:
                    print(f"{t(settings, 'Geçersiz ayar numarası.', 'Invalid setting number.')}")
            except ValueError:
                print(f"{t(settings, 'Geçersiz değer.', 'Invalid value.')}")
            continue

        result = predictor.predict(text, settings)
        if settings.get("persistent_memory"):
            save_entries(MEMORY_FILE, "cli", context.snapshot())

        if result.get("pending_math"):
            expr = result.get("pending_expression", "")
            print(f"{COLOR_GRAY}{t(settings, 'İşlem devam ediyor', 'Expression pending')}: {expr} ...\n{COLOR_RESET}")
            continue

        if result.get("math"):
            math_result = result
            color = ANSWER_COLORS.get(math_result["label_id"], COLOR_RESET)
            print(f"{COLOR_CYAN}{t(settings, 'Soru', 'Question')}:{COLOR_RESET} {text}")
            math_answer = math_result.get("answer", get_varied_response(math_result["label_id"], text))
            display_label = math_result.get("display_label", math_result["label"])
            print(f"   {COLOR_BOLD}{t(settings, 'Sınıf', 'Class')}:{COLOR_RESET} {color}{display_label}{COLOR_RESET}")
            if math_result.get("answer_is_result", math_result.get("math_result")):
                answer_prefix = t(settings, "Hesaplanan sonuç", "Calculated result")
                print(f"{COLOR_MAGENTA}-> {COLOR_BOLD}{answer_prefix}:{COLOR_RESET} {color}{math_answer}{COLOR_RESET}")
            elif math_result.get("text_result"):
                answer_prefix = t(settings, "Yanıt", "Result")
                print(f"{COLOR_MAGENTA}-> {COLOR_BOLD}{answer_prefix}:{COLOR_RESET} {color}{math_answer}{COLOR_RESET}")
            else:
                answer_prefix = t(settings, "Matematik cevabı", "Math answer")
                print(f"{COLOR_MAGENTA}-> {COLOR_BOLD}{answer_prefix}:{COLOR_RESET} {color}{math_answer}{COLOR_RESET}")
            if math_result.get("yes_no_answer"):
                print(f"   {COLOR_BOLD}{t(settings, 'Evet / Hayır cevabı', 'Yes / No answer')}:{COLOR_RESET} {math_result['yes_no_answer']}")
            print(f"   {COLOR_GRAY}{t(settings, 'Güven / Confidence', 'Confidence')}: {math_result['confidence']:.2f}{COLOR_RESET}")
            if math_result.get("math") and math_result.get("reason") and (
                    not math_result.get("math_result") or math_result["reason"] != math_answer):
                print(f"   {COLOR_GRAY}{t(settings, 'Hesaplama / karşılaştırma', 'Calculation / comparison')}: {math_result['reason']}{COLOR_RESET}")
            details = math_result.get("details", {})
            if "formula" in details:
                print(f"   {COLOR_GRAY}{details['formula']}{COLOR_RESET}")
            if "count" in details and "kind" in details:
                kind_label = {
                    "harf": t(settings, "Harf", "Letters"),
                    "sesli harf": t(settings, "Sesli harf", "Vowels"),
                    "ünsüz harf": t(settings, "Ünsüz harf", "Consonants"),
                    "letters": t(settings, "Harf", "Letters"),
                    "vowel": t(settings, "Sesli harf", "Vowels"),
                    "consonant": t(settings, "Ünsüz harf", "Consonants"),
                }.get(details["kind"], details["kind"])
                print(f"   {COLOR_GRAY}{kind_label}: {details['count']}{COLOR_RESET}")
            if "letter_count" in details:
                print(f"   {COLOR_GRAY}{t(settings, 'Harf sayısı', 'Letter count')}: {details['letter_count']}{COLOR_RESET}")
            if "counted_letters" in details:
                print(f"   {COLOR_GRAY}{t(settings, 'Sayılan harfler', 'Counted letters')}: {' '.join(details['counted_letters'])}{COLOR_RESET}")
            if "counted_letters" in details:
                print(f"   {COLOR_GRAY}{t(settings, 'Sayılan harfler', 'Counted letters')}: {' '.join(details['counted_letters'])}{COLOR_RESET}")
            if "requested_index" in details:
                print(f"   {COLOR_GRAY}{t(settings, 'İstenen sıra', 'Requested position')}: {details['requested_index']}{COLOR_RESET}")
            if "source_value" in details:
                print(f"   {COLOR_GRAY}{t(settings, 'Değerler', 'Values')}: {details['source_value']} {details['source_unit']} -> {details['converted_value']} {details['target_unit']}{COLOR_RESET}")
            if settings["show_distribution"]:
                distribution = " | ".join(
                    f"{item['name']}: {item['prob']:.2f}"
                    for item in math_result["probs"]
                )
                print(f"   {COLOR_GRAY}{distribution}{COLOR_RESET}")
            print(f"   {COLOR_GRAY}{t(settings, 'Token hızı', 'Token speed')}: 0 token/s{COLOR_RESET}\n")
            last_question = text
            last_answer = math_answer
            if settings.get("auto_copy") and copy_to_clipboard(math_answer):
                print(f"{COLOR_GRAY}{_copy_message(settings, True)}{COLOR_RESET}")
            if math_result.get("label_id") == 2 and settings.get("web_research"):
                _show_web_research(text, settings)
            continue

        label_idx = result["label_id"]
        confidence = result["confidence"]
        below_threshold = result["below_threshold"]
        forced_prediction = result["forced_prediction"]
        tokens_per_sec = result["tokens_per_sec"]
        elapsed = result.get("elapsed", 0.0)
        label = result["label"]

        # Confidence gate
        answer_color = ANSWER_COLORS.get(label_idx, COLOR_RESET)
        varied = get_varied_response(label_idx, text)
        varied_color = answer_color

        if below_threshold:
            print(f"{COLOR_MAGENTA}-> {t(settings, 'güven çok düşük', 'confidence too low')}: {confidence:.2f}, {t(settings, 'eşik', 'threshold')}: {settings['min_confidence']}{COLOR_RESET}")
        if forced_prediction:
            print(f"{COLOR_MAGENTA}-> {t(settings, 'AI tahmini zorlandı.', 'AI prediction was forced.')}"
                  f"{COLOR_RESET}")
            print(f"   {COLOR_BOLD}{t(settings, 'Tahmin', 'Prediction')}:{COLOR_RESET} {varied_color}{varied}{COLOR_RESET}  ({label})  (güven/confidence: {confidence:.2f})")
            print(f"   {COLOR_GRAY}{t(settings, 'Token hızı', 'Token speed')}: {tokens_per_sec:.1f} token/s  ({t(settings, 'süre', 'duration')}: {elapsed*1000:.1f} ms){COLOR_RESET}\n")
            last_question = text
            last_answer = varied
            if settings.get("auto_copy") and copy_to_clipboard(varied):
                print(f"{COLOR_GRAY}{_copy_message(settings, True)}{COLOR_RESET}")
            if settings.get("web_research") and (
                    below_threshold or result["raw_label_id"] == 2):
                _show_web_research(text, settings)
            continue

        print(f"{COLOR_CYAN}{t(settings, 'Soru', 'Question')}:{COLOR_RESET} {COLOR_BOLD}{text}{COLOR_RESET}")
        print(f"{COLOR_MAGENTA}-> {COLOR_BOLD}{t(settings, 'Cevap', 'Answer')}:{COLOR_RESET} {varied_color}{varied}{COLOR_RESET}  ({label})  (güven/confidence: {confidence:.2f})")
        if settings["show_distribution"]:
            dist = " | ".join(
                f"{item['name']}: {item['prob']:.2f}"
                for item in result["probs"]
            )
            print(f"   {COLOR_GRAY}{dist}{COLOR_RESET}")
        print(f"   {COLOR_GRAY}{t(settings, 'Token hızı', 'Token speed')}: {tokens_per_sec:.1f} token/s  ({t(settings, 'süre', 'duration')}: {elapsed*1000:.1f} ms){COLOR_RESET}\n")

        last_question = text
        last_answer = varied
        if settings.get("auto_copy") and copy_to_clipboard(varied):
            print(f"{COLOR_GRAY}{_copy_message(settings, True)}{COLOR_RESET}")
        if result.get("uncertainty_reason"):
            print(f"   {COLOR_GRAY}{t(settings, 'Belirsizlik', 'Uncertainty')}: {result['uncertainty_reason']}{COLOR_RESET}")
        if result.get("question_type"):
            print(f"   {COLOR_GRAY}{t(settings, 'Soru türü', 'Question type')}: {result['question_type']}{COLOR_RESET}")
        if label_idx == 2 and settings.get("web_research") and result.get(
                "needs_web", True):
            _show_web_research(text, settings)


if __name__ == "__main__":
    main()
